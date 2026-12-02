"""Assess Dex3 transfer from simulator telemetry, independently of policy targets."""
import numpy as np


def evaluate_transfer(samples, destination, *, timestep=.02, collision_limit_n=150, base_goal=None):
    """Record the first failed gate in chronological order."""
    position = np.asarray(samples["position"])
    hands = np.asarray(samples["hand_contact"])
    thumb = np.asarray(samples["thumb_contact"])
    support = np.asarray(samples["destination_contact"])
    speed = np.asarray(samples["speed"])
    angular_speed = np.asarray(samples["angular_speed"])
    collision = np.asarray(samples["collision"])
    safe = (not samples["fall"] and np.isfinite(position).all()
            and np.isfinite(collision).all() and not np.any(collision > collision_limit_n))
    height = position[:, 2] - position[0, 2]
    travel = np.linalg.norm(position[:, :2] - position[0, :2], axis=1)
    near_goal = np.linalg.norm(position[:, :2] - np.asarray(destination)[:2], axis=1) < .045
    if "inside_destination" in samples:
        near_goal &= np.asarray(samples["inside_destination"], dtype=bool)

    def sustained(mask, seconds, after=0):
        required = int(np.ceil(seconds / timestep))
        streak = 0
        for index in range(after, len(mask)):
            streak = streak + 1 if mask[index] else 0
            if streak >= required:
                return index
        return None

    holding = (height > .075) & hands & thumb
    held_at_end = bool(len(holding) >= round(.75 / timestep) and
                       np.all(holding[-round(.75 / timestep):]))
    gates = [
        ("grasp", hands & thumb, .08),
        ("lift", holding, .12),
    ]
    if base_goal is not None:
        base = np.asarray(samples["base_xy"])
        arrived = np.linalg.norm(base - base_goal, axis=1) < .12
        displacement = np.linalg.norm(base - base[0], axis=1)
        moving = np.flatnonzero(displacement > .10)
        continuity = holding.copy()
        if moving.size:
            continuity[moving[0]:] = np.logical_and.accumulate(holding[moving[0]:])
        gates.append(("held_navigation", arrived & (displacement > .45) & continuity, .24))
    gates.extend((
        ("carry", (travel > .10) & (height > .055) & hands, .12),
        ("release", near_goal & support & ~hands, .12),
    ))
    passed = {}
    index = 0
    for name, mask, duration in gates:
        index = sustained(mask, duration, index)
        if index is None:
            break
        passed[name] = (index + 1) * timestep
    else:
        stable = near_goal & support & ~hands & (speed < .025) & (angular_speed < .25)
        unstable = np.flatnonzero(~stable)
        final_window = max(index, unstable[-1] + 1 if unstable.size else 0)
        settled = sustained(stable, .75, final_window)
        name = "stabilize" if settled is None else None
        if settled is not None:
            passed["stabilize"] = (settled + 1) * timestep
    return {"success": name is None and safe, "first_failed_gate": name,
            "pick_success": bool(safe and held_at_end and "lift" in passed),
            "gate_times_s": passed, "safe": bool(safe),
            "peak_unintended_contact_n": float(np.max(collision)),
            "max_lift_m": float(np.max(height)),
            "final_xy_error_m": float(np.linalg.norm(position[-1, :2] - np.asarray(destination)[:2]))}
