"""Frozen onboard manipulation experiments with independent MuJoCo scoring."""

import argparse
import hashlib
import itertools
import json
import sys
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np
from evaluate_onboard_cart_push import add_cart
from evaluate_reconstructed_manipulation import (
    DEPTH_GROUPS,
    RGB_GROUPS,
    ROOT,
    TrialVideo,
    WarpSceneCamera,
    configure_fixture,
    registered_splats,
    tabletop,
)
from scipy.spatial.transform import Rotation
from test_onboard_stationary_pick import (
    TwoPointControl,
    add_dex3_head_camera,
    build_robot_scene,
)

from humanoid_skill_lab.evaluation.manipulation_v2 import ManipulationEvaluator
from humanoid_skill_lab.perception.astra_detector import (
    MODEL,
    GPTError,
    preflight,
    write_astra_config,
)
from humanoid_skill_lab.perception.manipulation_geometry import Uncertain
from humanoid_skill_lab.perception.onboard_camera import OnboardCamera
from humanoid_skill_lab.skills.manipulation_v2 import (
    MOBILE,
    MODES,
    ROUTES,
    approach_reference,
    camera_kinematic_state,
    command,
    run_agent,
    supported,
    walking_reference,
)
from humanoid_skill_lab.skills.onboard_navigation import estimate_floor

ROBOT = ROOT / "vendor/ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof_dex3.xml"
BUNDLES = ROOT / "outputs/dex3_comparison_v1/scenes"
SCENES = ("office", "coastal", "urban", "japanese_modern")
DURATION = {
    "settle": 0.35,
    "approach": 1.5,
    "grasp": 0.7,
    "lift": 1.75,
    "transport": 1.5,
    "place": 0.95,
    "release": 1.5,
    "push": 1.2,
}
GOALS = {"on": "on the table", "inside": "inside the cyan tray", "beside": "beside the cup"}
INTENTS = {
    "locomotion": "Walk forward 30 cm.",
    "stationary_grasp": "Grasp the {} without lifting.",
    "lift_hold": "Lift the {} and keep holding it.",
    "pick_place": "Put the {} {}.",
    "ground_pickup": "Pick up the {} from the ground and hold it.",
    "bimanual_carry": "Carry the {} forward 30 cm with both hands.",
    "handoff": "Hand the {} to the receiving hand.",
    "cart_push": "Push the cart forward 10 cm.",
}


def save(path, value):
    path.write_text(json.dumps(value, default=lambda a: a.tolist(), indent=2, allow_nan=False) + "\n")


def fixture(spec, out, case, cell):
    task, asset = case["task"], case["object"]
    configure_fixture(spec, out, hidden=case["hidden"], object_name=asset, workcell=cell)
    spec.delete(spec.body("env_target"))
    base = spec.body("pelvis")
    rotation = Rotation.from_quat(base.quat, scalar_first=True)
    start = np.r_[base.pos[:2], 0.0]
    body = spec.body("env_pick_" + asset)
    support = spec.geom("env_calibrated_desk_top")
    dest = start + rotation.apply([0.47, 0.10, support.pos[2] + support.size[2]])
    if task in MOBILE:
        spec.delete(support)
        if task in ("locomotion", "cart_push"):
            spec.delete(body)
        else:
            body.pos = start + rotation.apply([0.48, -0.08, tabletop.ASSETS[asset].dimensions[2] / 2 + 0.003])
        if task == "cart_push":
            add_cart(spec, case["hidden"], False, start, rotation)
        if task == "handoff":
            spec.worldbody.add_geom(
                name="receiver",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=start + rotation.apply([0.8, 0.15, 0.86]),
                size=[0.10, 0.08, 0.015],
                rgba=[0.9, 0.65, 0.48, 1.0],
                group=2,
            )
    elif task == "pick_place":
        if case["relation"] == "inside":
            tabletop.add_tray(spec, "tray", dest + [0.0, 0.0, 0.008], rotation)
        elif case["relation"] == "beside":
            spec.worldbody.add_geom(
                name="cup",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=dest + [0.0, 0.0, 0.06],
                size=[0.04, 0.06, 0.0],
                rgba=[0.95, 0.95, 0.95, 1.0],
                group=2,
            )
    if case["fixed"]:
        spec.add_equality(
            name="base_fixture", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="pelvis"
        )


def rollout(case, out, config, log):
    bundle = BUNDLES / case["scene"]
    scene, splat, cell = tabletop.SCENE, tabletop.SPLATS, None
    if case["scene"] != "office":
        scene, splat = bundle / "scene.xml", bundle / "scene.spz"
        cell = json.loads((bundle / "workcell.json").read_text())["selected"][0]
    registration = json.loads(scene.with_name("manifest.json").read_text())
    splats = registered_splats(splat, registration["worldlabs_native_to_sim"])

    def render(model, data, name, resolution):
        return WarpSceneCamera(
            model,
            data,
            name,
            splats,
            resolution=resolution,
            rgb_groups=RGB_GROUPS,
            depth_groups=DEPTH_GROUPS,
            contact_capacity=128,
            constraint_capacity=512,
        )

    model = build_robot_scene(
        ROBOT,
        scene,
        out / "fixture.xml",
        head_camera=True,
        realistic_robot=True,
        configure=lambda spec: fixture(spec, out, case, cell),
    )
    spec = mujoco.MjSpec.from_file(str(ROBOT))
    spec.delete(spec.geom("floor"))
    add_dex3_head_camera(spec)
    calibration = spec.compile()
    data = mujoco.MjData(model)
    names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    meta = json.loads((ROOT / "checkpoints/scalebfm_m_metadata.json").read_text())
    defaults = dict(zip(meta["joint_names"], meta["default_dof_pos"], strict=True))
    initial = np.array([defaults.get(n, 0.0) for n in names])
    initial[names.index("right_elbow_joint")] = 0.8
    addresses = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    data.qpos[addresses] = initial
    mujoco.mj_forward(model, data)
    if not case["fixed"]:
        feet = [model.body(h + "_ankle_roll_link").id for h in ("left", "right")]
        soles = np.isin(model.geom_bodyid, feet) & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        data.qpos[2] += 0.002 - min(data.geom_xpos[soles, 2] - model.geom_size[soles, 0])
        mujoco.mj_forward(model, data)
    control = TwoPointControl(
        ROBOT, calibration, names, initial, [], out, cartesian_reference=True, mode=case["mode"]
    )
    # Nominal stance is a robot calibration, independent of the observed floor.
    ankles = [calibration.body(h + "_ankle_roll_link").id for h in ("left", "right")]
    pads_on_feet = np.isin(calibration.geom_bodyid, ankles) & (
        calibration.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE
    )
    stance_height = max(calibration.geom_size[pads_on_feet, 0] - control.state.geom_xpos[pads_on_feet, 2])
    closed = initial.copy()
    pads = {}
    for side, sign in (("right", 1), ("left", -1)):
        for name, value in {
            "thumb_1": -0.8,
            "thumb_2": -1.5,
            "index_0": 1.0,
            "index_1": 1.2,
            "middle_0": 1.0,
            "middle_1": 1.2,
        }.items():
            closed[names.index(f"{side}_hand_{name}_joint")] = value * sign
        fk = control.state
        fk.qpos[control.addresses] = (initial + closed) / 2
        mujoco.mj_kinematics(calibration, fk)
        wrist = fk.body(side + "_wrist_yaw_link")
        clouds = []
        for finger in ("thumb_2", "index_1"):
            link = calibration.body(side + "_hand_" + finger + "_link").id
            g = np.flatnonzero((calibration.geom_bodyid == link) & (calibration.geom_contype != 0))[0]
            mesh = calibration.geom_dataid[g]
            begin = calibration.mesh_vertadr[mesh]
            vertices = calibration.mesh_vert[begin : begin + calibration.mesh_vertnum[mesh]]
            clouds.append(vertices @ fk.geom_xmat[g].reshape(3, 3).T + fk.geom_xpos[g])
        axis = clouds[1].mean(axis=0) - clouds[0].mean(axis=0)
        pinch = np.mean(
            [
                cloud[cloud @ direction >= np.quantile(cloud @ direction, 0.85)].mean(axis=0)
                for cloud, direction in zip(clouds, (axis, -axis), strict=True)
            ],
            axis=0,
        )
        pads[side] = (pinch - wrist.xpos) @ wrist.xmat.reshape(3, 3)
    camera = OnboardCamera(
        model,
        camera_name="head_rgbd",
        joint_names=names,
        hybrid_renderer=render(model, data, "head_rgbd", (320, 240)),
    )
    video = TrialVideo(out / "synchronized.mp4", render)
    video.fps = 8
    physics = ManipulationEvaluator(model, data, case)
    dt = model.opt.timestep
    previous = initial.copy()
    traces = []
    execution_s = 0.0

    def execute(stage, cmd):
        nonlocal execution_s
        started = time.monotonic()
        try:
            actuate(stage, cmd)
        finally:
            execution_s += time.monotonic() - started

    def actuate(stage, cmd):
        nonlocal previous
        attitude = Rotation.align_vectors([0.0, 0.0, 1.0], cmd["up"])[0].as_quat(scalar_first=True)
        angular = np.zeros(3)
        travel = cmd["travel"]
        pelvis = None if case["mode"] == 1 else np.r_[travel * 0.35, -cmd.get("lowering", 0.0)]
        for step in range(round(DURATION[stage] / dt)):
            elapsed = step * dt
            q = camera.joint_positions(data)
            rates = (q - previous) / dt
            previous = q
            if step % round(0.02 / dt) == 0:
                walking = case["task"] == "locomotion"
                reaching = case["task"] in MOBILE and stage == "approach"
                if walking or reaching:
                    # Refresh balance at the policy rate from current head depth.
                    frame = camera.observe(data, "onboard_vision")
                    if walking:
                        update = command(
                            frame, {}, {"task": "locomotion"}, stage, 0, calibration, names, pads, {}
                        )
                    floor = estimate_floor(calibration, "head_rgbd", names, frame)
                    if floor is None:
                        raise Uncertain("no_feasible_corridor")
                    up, height = floor
                    level = Rotation.align_vectors([0.0, 0.0, 1.0], up)[0]
                    old = Rotation.from_quat(attitude, scalar_first=True)
                    measured = (old.inv() * level).as_rotvec() / 0.02
                    angular = 0.4 * angular + 0.6 * np.clip(measured, -4.0, 4.0)
                    attitude = level.as_quat(scalar_first=True)
                    if walking:
                        pelvis = level.inv().apply(
                            walking_reference(update["travel"], case["mode"], elapsed, stance_height - height)
                        )
                    else:
                        if up[2] < 0.80:
                            raise Uncertain("balance_limit")
                        fk, _, _ = camera_kinematic_state(calibration, "head_rgbd", names, frame)
                        if pelvis is not None:
                            if step == 0:
                                target_height = height - cmd.get("lowering", 0.0)
                            dz = np.clip(target_height - height, -0.04, 0.04)
                            pelvis = dz * up
                for hand, (xyz, quat) in cmd["poses"].items():
                    if stage == "release" and elapsed < 0.35:
                        continue
                    if reaching:
                        xyz = approach_reference(fk.body(hand + "_wrist_yaw_link").xpos, xyz)
                    orientation = Rotation.from_quat(quat, scalar_first=True)
                    if hand == "right":
                        control.command(xyz, orientation)
                    else:
                        control.command_left(xyz, orientation)
                control.update(q, rates, None, pelvis=pelvis, attitude=attitude, angular=angular)
                traces.append(
                    {
                        "time": data.time,
                        "stage": stage,
                        "mode": case["mode"],
                        "wrist": control.state.body("right_wrist_yaw_link").xpos.copy(),
                        "reference": control.right_position,
                        "pelvis_reference": pelvis,
                        "attitude": attitude,
                        "angular_rate": angular,
                        "joint_position": q,
                        "wrist_residual_m": float(
                            np.linalg.norm(
                                control.state.body("right_wrist_yaw_link").xpos - control.right_position
                            )
                        ),
                        "target": control.target.copy(),
                    }
                )
            closure = cmd["grip"]
            if stage == "grasp":
                closure *= min(1.0, elapsed / 0.55)
            elif stage == "release":
                closure = max(0.0, 1 - elapsed / 0.3)
            desired = initial + closure * (closed - initial)
            if stage == "grasp":
                for i, name in enumerate(names):
                    if "_hand_thumb" in name:
                        desired[i] = initial[i] + np.clip((elapsed - 0.35) / 0.32, 0.0, 1.0) * (
                            closed[i] - initial[i]
                        )
            if "left" not in cmd["poses"]:
                for i, name in enumerate(names):
                    if name.startswith("left_hand_"):
                        desired[i] = initial[i]
            torque = 35 * (desired - q) - 1.2 * rates
            torque[control.indices] = control.torque(q, rates)
            data.ctrl[:] = np.clip(torque, *model.actuator_ctrlrange.T)
            mujoco.mj_step(model, data)
            physics.sample(data)
            video.record(model, data, camera, stage)

    try:
        video.record(model, data, camera, "observe")
        judgment, failure = run_agent(
            case["instruction"],
            case["task"],
            config,
            out,
            lambda: camera.observe(data, "onboard_vision"),
            execute,
            calibration,
            names,
            pads,
            log,
        )
        metrics = physics.metrics()
        if not failure and not metrics["physical_success"] and case["task"] in ("locomotion", "cart_push"):
            failure = "fall" if metrics["fell"] else "insufficient_directed_travel"
        if not failure and not metrics["physical_success"]:
            failure = (
                "fall"
                if metrics["fell"]
                else "missed_contact"
                if not metrics["contact"]
                else "insufficient_hold"
                if metrics["max_hold_s"] < 1
                else "destination_or_release"
            )
        video.finish({"first_failure": failure}, metrics["physical_success"])
        return dict(
            status="completed",
            simulated_s=data.time,
            execution_s=execution_s,
            semantic=judgment,
            failure=failure,
            **metrics,
        )
    finally:
        video.close()
        camera.close()
        save(out / "control.json", traces)
        save(out / "physics.json", dict(simulated_s=data.time, **physics.metrics()))


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scalebfm-mode", type=int, choices=range(3), nargs="+", default=[0, 1, 2])
    parser.add_argument("--task", choices=ROUTES, nargs="+", default=list(ROUTES))
    parser.add_argument("--scene", choices=SCENES, nargs="+", default=SCENES)
    parser.add_argument(
        "--object", choices=tabletop.ASSETS, nargs="+", default=["orange", "can", "carton", "banana"]
    )
    parser.add_argument("--relation", choices=GOALS, default="on")
    parser.add_argument("--instruction")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--validation", action="store_true", help="Matched transfer panel with all modes")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.validation and args.instruction:
        parser.error("The validation panel uses frozen task instructions")
    if args.instruction and (len(args.task) != 1 or len(args.object) != 1):
        parser.error("Select one --task and --object for a custom instruction")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    config = root / "astra.json"
    write_astra_config(config)
    cases = []
    for scene, task, obj, mode in itertools.product(args.scene, args.task, args.object, args.scalebfm_mode):
        if args.validation:
            panel = {
                "stationary_grasp": "orange",
                "lift_hold": "can",
                "pick_place": "carton",
                "ground_pickup": "orange",
                "bimanual_carry": "banana",
                "handoff": "carton",
            }
            if obj != panel.get(task, args.object[0]):
                continue
        if task in ("locomotion", "cart_push") and obj != args.object[0]:
            continue
        instruction = args.instruction or INTENTS[task].format(
            tabletop.ASSETS[obj].label, GOALS[args.relation]
        )
        cases.append(
            {
                "scene": scene,
                "task": task,
                "object": obj,
                "instruction": instruction,
                "relation": args.relation,
                "mode": mode,
                "control": MODES[mode],
                "fixed": args.fixed,
                "hidden": args.hidden,
                "status": "pending" if supported(task, mode) else "unsupported",
            }
        )
    if not cases:
        parser.error("No requested task and object pair is in the validation panel")
    files = [
        Path(__file__),
        ROOT / "scripts/test_onboard_stationary_pick.py",
        ROOT / "scripts/evaluate_onboard_cart_push.py",
        ROOT / "scripts/evaluate_reconstructed_manipulation.py",
        ROOT / "scene_reconstruction/scalebfm.py",
        ROOT / "checkpoints/scalebfm_m.pt",
        ROOT / "checkpoints/scalebfm_m_metadata.json",
        *sorted((ROOT / "humanoid_skill_lab").rglob("*.py")),
    ]
    files = [p.resolve() for p in files if "tests" not in p.parts]
    for name in args.scene:
        scene = tabletop.SCENE if name == "office" else BUNDLES / name / "scene.xml"
        files.extend([scene, scene.with_name("manifest.json")])
        if name == "office":
            files.append(tabletop.SPLATS)
        else:
            files.extend([scene.with_name("scene.spz"), scene.with_name("workcell.json")])
    files.extend([ROBOT, config])
    save(
        root / "freeze.json",
        {
            "model": MODEL,
            "version": "2.2",
            "command": sys.argv,
            "renderer": "warp_gaussian_rgb_mesh_depth",
            "files": {
                ("astra.json" if p == config else str(p.relative_to(ROOT))): fingerprint(p) for p in files
            },
        },
    )
    save(root / "summary.json", cases)
    if args.dry_run or not any(c["status"] == "pending" for c in cases):
        return
    try:
        preflight(config, root / "preflight")
    except GPTError as error:
        save(root / "preflight_error.json", {"error": str(error)})
        raise
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    # Warp textures and allocator pools may survive Python camera teardown.
    # End each CUDA context with its rollout, including on provider errors.
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        futures = {
            pool.submit(run_case, root, config, i, c): i
            for i, c in enumerate(cases)
            if c["status"] == "pending"
        }
        for future in as_completed(futures):
            i = futures[future]
            cases[i] = future.result()
            save(root / "summary.json", cases)
            print(cases[i], flush=True)


def run_case(root, config, i, case):
    out = root / f"trial_{i:04}"
    out.mkdir()
    case["directory"] = out.name
    start = time.monotonic()
    log = []
    try:
        case.update(rollout(case, out, config, log))
    except GPTError as error:
        case.update(status="agent_error", failure=str(error))
    except Exception:  # noqa: BLE001 - preserve other trials and the full traceback
        (out / "runtime_error.log").write_text(traceback.format_exc())
        case.update(status="runtime_error")
    case["wall_s"] = time.monotonic() - start
    if case["status"] == "agent_error":
        for p in out.rglob("call.json"):
            attempts = json.loads(p.read_text())["attempts"]
            if attempts and attempts[-1]["status"] == "api_error":
                case["provider_error"] = attempts[-1]
    case["api_s"] = sum(json.loads(p.read_text())["latency_seconds"] for p in out.rglob("call.json"))
    save(out / "stages.json", log)
    return case


if __name__ == "__main__":
    main()
