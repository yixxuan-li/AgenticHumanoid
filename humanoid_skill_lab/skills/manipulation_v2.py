"""Bounded semantic supervision. Never carry geometry between camera frames."""

from collections import Counter
from dataclasses import asdict

import mujoco
import numpy as np

from humanoid_skill_lab.perception.astra_detector import (
    GROUND,
    GPTError,
    request,
    segment,
)
from humanoid_skill_lab.perception.manipulation_geometry import (
    Uncertain,
    candidates,
    corridor,
    estimate,
    placement,
    pointmap,
)
from humanoid_skill_lab.perception.relative_target import camera_kinematic_state

from .onboard_navigation import estimate_floor

PICK = "observe approach grasp"
LIFT = PICK + " lift"
PLACE = LIFT + " transport place release verify"
ROUTES = {
    "locomotion": "observe transport verify",
    "stationary_grasp": PICK + " verify",
    "lift_hold": LIFT + " verify",
    "pick_place": PLACE,
    "ground_pickup": LIFT + " verify",
    "bimanual_carry": LIFT + " transport verify",
    "handoff": PLACE,
    "cart_push": "observe approach push verify",
}
MOBILE = {"ground_pickup", "bimanual_carry", "handoff", "cart_push", "locomotion"}
MODES = ("Pelvis-1", "UMI-2", "VR-3")
PLAN = """Translate intent into JSON with task, stages (array), target (noun phrase),
destination (noun phrase or null), relation (on, inside, beside or null).
Use only the supplied legal sequences. Handoff means transfer onto the receiving hand. Use relation "on" for handoff.
For pick_place, the destination and relation must both be present.
For locomotion target is the string forward. Do not encode coordinates, estimates or routes in the descriptions."""
SUPERVISE = (
    """Supervise only the current stage of the supplied plan using this fresh image.
Return JSON with action (continue, retry, reacquire, alternate, terminate), reason (string),
judgment (success, failure, unknown), object and goal. Continue authorizes this stage.
On uncertainty use reacquire. On a missed grasp use alternate or retry to restart
approach. At verify use continue with the final verdict even on failure. Use
reacquire only if another camera reading is needed. At observe judge visibility.
Terminate if unsafe. At verify assess the final task independently, including release,
hand separation and support when placement was requested. Do not infer unseen success.
Object and goal are nested groundings following the specification below. Use null for
goal unless placing or transporting to a destination or verifying placement.
For locomotion both are null. For cart push ground the handle.\n"""
    + GROUND
)


def supported(task, mode):
    return task in ROUTES and type(mode) is int and mode in ((0, 2) if task == "locomotion" else (1, 2))


def validate_plan(plan, task):
    # A receiving palm is a support. No other handoff relation has a controller.
    if task == "handoff" and isinstance(plan, dict) and plan.get("relation") != "on":
        raise GPTError("Handoff requires a receiving surface")
    if (
        not isinstance(plan, dict)
        or plan.get("task") != task
        or plan.get("stages") != ROUTES[task].split()
        or not isinstance(plan.get("target"), str)
        or not plan["target"].strip()
        or (
            task in ("pick_place", "handoff")
            and (
                plan.get("relation") not in ("on", "inside", "beside")
                or not isinstance(plan.get("destination"), str)
                or not plan["destination"].strip()
            )
        )
    ):
        raise GPTError("Invalid task or unsafe stage sequence")
    return {key: plan.get(key) for key in ("task", "stages", "target", "destination", "relation")}


def grounded(obs, points, origin, answer):
    if answer is None:
        raise Uncertain("missing_grounding")
    mask = segment(obs, answer)
    if not mask.any():
        raise Uncertain(answer["visibility"] if answer["visibility"] != "visible" else "invalid_depth")
    return estimate(points, mask, answer["shape"], origin), mask


def external_points(calibration, state, points, origin):
    """Only remove returns explained by a rendered robot surface on that exact ray."""
    mujoco.mj_forward(calibration, state)
    groups = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    vectors = points - origin
    lengths = np.linalg.norm(vectors, axis=1)
    keep = np.ones(len(points), bool)
    for i in np.flatnonzero((lengths > 0.05) & (lengths < 1.35)):
        distance = mujoco.mj_ray(calibration, state, origin, vectors[i] / lengths[i], groups, False, -1, None)
        keep[i] = abs(distance - lengths[i]) > 0.008
    return points[keep]


def walking_reference(travel, mode, elapsed, height_error):
    """Ramp the level-frame pelvis command over the first quarter second."""
    gain = {0: 0.43, 2: 0.53}[mode]
    return np.r_[travel * gain * min(1.0, elapsed / 0.25), height_error]


def approach_reference(measured, goal):
    """Limit lead over encoder FK even when the wrist cannot follow the trajectory."""
    delta = goal - measured
    return measured + delta * min(1.0, 0.12 / max(np.linalg.norm(delta), 1e-8))


def available_lowering(calibration, state, height):
    """Conservative pelvis travel from current floor range and a flexed leg model."""
    hip, knee, ankle = (
        state.body("right_" + name + "_link").xpos for name in ("hip_pitch", "knee", "ankle_pitch")
    )
    thigh, shin = np.linalg.norm(hip - knee), np.linalg.norm(knee - ankle)
    flexion = calibration.joint("right_knee_joint").range[1] - 0.35
    folded = np.sqrt(thigh**2 + shin**2 + 2 * thigh * shin * np.cos(flexion))
    return max(0.0, height - (folded - hip[2] + 0.07))


def command(obs, answer, plan, stage, strategy, calibration, names, pads, log):
    state, origin, axes = camera_kinematic_state(calibration, "head_rgbd", names, obs)
    points = pointmap(obs, origin, axes)
    valid = np.isfinite(obs.depth) & (obs.depth > 0.05) & (obs.depth < 4.0)
    wrists = {h: state.body(h + "_wrist_yaw_link").xpos.copy() for h in ("right", "left")}
    task = plan["task"]
    mobile = task in MOBILE
    floor = estimate_floor(calibration, "head_rgbd", names, obs)
    up = floor[0] if floor else np.array([0.0, 0.0, 1.0])
    result = {"poses": {}, "grip": 0.0, "up": up, "travel": np.zeros(2)}
    mask = np.zeros(valid.shape, bool)
    if task != "locomotion":
        obj, mask = grounded(obs, points, origin, answer.get("object"))
        log["geometry"] = asdict(obj)
    if mobile or stage in ("observe", "approach", "grasp"):
        external = external_points(calibration, state, points[valid & ~mask], origin)
    if mobile and stage in ("observe", "approach", "transport", "push"):
        if floor is None:
            raise Uncertain("no_feasible_corridor")
        radius, offset = (
            (0.0, np.zeros(2))
            if task == "locomotion"
            else (np.linalg.norm(obj.dimensions) / 2, obj.center[:2])
        )
        route = corridor(external, *floor, radius, offset)
        if stage in ("transport", "push"):
            result["travel"] = route
    if task == "locomotion":
        return result
    if stage in ("observe", "approach", "grasp"):
        lowering = 0.0
        if mobile and floor is not None and stage != "grasp":
            lowering = available_lowering(calibration, state, floor[1])
        options = candidates(obj, external, wrists, pads, lowering=lowering)
        log["candidates"] = options
        feasible = [
            c for c in options if c["feasible"] and (c["kind"] == "bimanual") == (task == "bimanual_carry")
        ]
        if not feasible:
            raise Uncertain("no_feasible_grasp")
        selected = feasible[strategy % len(feasible)]
        log["strategy"] = selected["kind"]
        result["poses"] = selected["poses"]
        result["lowering"] = selected["lowering_m"]
        if stage == "grasp":
            result["grip"] = 1.0
        return result
    delta = np.zeros(3)
    result["grip"] = 1.0
    if stage == "lift":
        delta = 0.11 * up
        if mobile:
            result["lowering"] = -0.11
    if stage == "transport" and task == "bimanual_carry":
        delta[:2] = result["travel"] * 0.4
    if stage == "push":
        result["grip"] = 0.0
        delta[:2] = result["travel"] * 0.45
    if stage in ("transport", "place") and task in ("pick_place", "handoff"):
        dest, region = grounded(obs, points, origin, answer.get("goal"))
        log["destination"] = asdict(dest)
        goal = placement(obj, dest, points, region, plan["relation"])
        log["placement"] = goal
        delta = goal - obj.center + (0.10 if stage == "transport" else 0.008) * up
    if stage == "release":
        result["grip"] = 0.0
        delta = 0.1 * up + [-0.065, 0.0, 0.0]
    for hand in ("right", "left") if task == "bimanual_carry" else ("right",):
        result["poses"][hand] = (wrists[hand] + delta, state.body(hand + "_wrist_yaw_link").xquat.copy())
    return result


def release_evidence(obs, answer, plan, calibration, names):
    """Return predicates only. Neither a pose nor a distance survives the observation."""
    state, origin, axes = camera_kinematic_state(calibration, "head_rgbd", names, obs)
    points = pointmap(obs, origin, axes)
    if not answer.get("object") or not answer.get("goal"):
        raise Uncertain("unobserved_release")
    obj, _ = grounded(obs, points, origin, answer["object"])
    dest, mask = grounded(obs, points, origin, answer["goal"])
    fingertips = [state.body(f"right_hand_{n}_link").xpos for n in ("thumb_2", "index_1", "middle_1")]
    radius = max(obj.dimensions) / 2
    separated = np.linalg.norm(fingertips - obj.center, axis=1).min() > radius + 0.025
    patch = points[mask]
    low, high = np.quantile(patch, [0.02, 0.98], axis=0)
    if plan["relation"] == "beside":
        distance = np.linalg.norm(obj.center[:2] - dest.center[:2])
        correct = radius < distance <= 0.20
    else:
        margin = radius if plan["relation"] == "inside" else 0.0
        correct = np.all((low[:2] + margin <= obj.center[:2]) & (obj.center[:2] <= high[:2] - margin))
        correct &= abs(obj.center[2] - np.median(patch[:, 2]) - radius) < 0.035
    return bool(separated and correct)


def run_agent(instruction, task, config, output, observe, execute, calibration, names, pads, log):
    plan = validate_plan(
        request(
            config, output / "plan", PLAN, {"instruction": instruction, "sequences": ROUTES}, mode="plan"
        ),
        task,
    )
    retries = Counter()
    strategy = index = 0
    issue = None
    release_confirmed = False
    while index < len(plan["stages"]):
        stage = plan["stages"][index]
        obs = observe()
        entry = {"stage": stage, "timestamp": obs.timestamp, "attempt": retries[stage]}
        log.append(entry)
        answer = request(
            config,
            output / f"decision_{len(log):03}",
            SUPERVISE,
            {
                "instruction": instruction,
                "plan": plan,
                "stage": stage,
                "uncertainty": issue,
                "attempts": retries[stage],
            },
            obs,
        )
        if (
            not isinstance(answer, dict)
            or answer.get("action") not in ("continue", "retry", "reacquire", "alternate", "terminate")
            or answer.get("judgment") not in ("unknown", "success", "failure")
            or not isinstance(answer.get("reason"), str)
        ):
            raise GPTError("Invalid supervisor response")
        entry["decision"] = answer
        action = answer["action"]
        if action == "terminate":
            if task in MOBILE and stage == "observe":
                try:
                    command(obs, answer, plan, stage, strategy, calibration, names, pads, entry)
                except Uncertain as error:
                    entry["failure"] = str(error)
                    if str(error) == "no_feasible_corridor":
                        return answer["judgment"], stage + ":no_feasible_corridor"
            return answer["judgment"], stage + ":terminated"
        if stage == "verify" and action == "continue":
            if "release" in plan["stages"]:
                try:
                    entry["separated_at_destination"] = release_evidence(
                        obs, answer, plan, calibration, names
                    )
                except Uncertain as error:
                    entry["failure"] = str(error)
                    return answer["judgment"], "verify:" + str(error)
                if not entry["separated_at_destination"]:
                    return answer["judgment"], "verify:release_unconfirmed"
                if not release_confirmed:
                    execute(
                        "settle",
                        {"poses": {}, "grip": 0.0, "up": np.array([0.0, 0.0, 1.0]), "travel": np.zeros(2)},
                    )
                    release_confirmed = True
                    continue
            return answer["judgment"], None
        try:
            if action != "continue":
                raise Uncertain(action)
            cmd = command(obs, answer, plan, stage, strategy, calibration, names, pads, entry)
            if stage != "observe":
                execute(stage, cmd)
            index += 1
            issue = None
        except Uncertain as error:
            issue = entry["failure"] = str(error)
            if issue in ("no_feasible_corridor", "balance_limit") or retries[stage] >= 3:
                return answer["judgment"] if stage == "verify" else "unknown", stage + ":" + issue
            retries[stage] += 1
            if action == "alternate":
                strategy += 1
            if action in ("alternate", "retry") and stage in ("grasp", "lift"):
                index = plan["stages"].index("approach")
    return "unknown", "unverified"
