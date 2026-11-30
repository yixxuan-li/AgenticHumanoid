"""Transparent motion tools. No primitive implements a complete contact task."""
import numpy as np
from scipy.spatial.transform import Rotation
from humanoid_skill_lab.types import Truth
from .schema import ADAPTIVE_PRIMITIVES


def start(stage, belief, provider, now, frame="world", memory=None):
    primitive, p = stage["primitive"], stage["parameters"]
    memory = {} if memory is None else memory
    def pose_for(name, max_age=.25):
        pose = memory.get(name) if name.startswith("snapshot_") else belief.poses.get(name)
        if pose is None or pose.frame != "world" or now-pose.timestamp > max_age or pose.timestamp > now:
            raise ValueError("Target pose is absent, stale, or in an unsupported frame")
        return pose
    if primitive == "snapshot":
        captured = {"snapshot_"+name:pose_for(name) for name in p["references"]}
        memory.update(captured)
        return
    body = p.get("hand", "right") + "_wrist_yaw_link"
    current, _ = provider.sample(now, [0])
    rotation = provider.frame_rotation if frame == "episode" else np.eye(3)
    if p.get("offset_frame") == "goal":
        refs = p["direction_references"]
        a,b = [np.asarray(pose_for(name,p.get("max_pose_age",.25) if name.startswith("snapshot_") else .25).position) for name in refs]
        direction = b-a
        if np.linalg.norm(direction[:2]) < .015:
            raise ValueError("Goal direction is degenerate")
        rotation = Rotation.from_euler("z",np.arctan2(direction[1],direction[0])).as_matrix()
    if primitive in {"wait", "observe"}:
        return
    if primitive in ADAPTIVE_PRIMITIVES:
        measured = np.asarray(belief.root_position, dtype=float)
        if measured.shape != (3,) or not np.isfinite(measured).all() or not 0 <= now - belief.timestamp <= .25:
            raise ValueError("Adaptive motion needs fresh measured root position")
    if primitive == "orient_to_pose":
        point = np.asarray(pose_for(p["reference"]).position)
        delta = (rotation.T @ (point - measured))[:2]
        if np.linalg.norm(delta) < .05:
            raise ValueError("Orientation landmark is too close")
        yaw = float(np.clip(np.arctan2(delta[1], delta[0]), -p["max_yaw"], p["max_yaw"]))
        quaternion = Rotation.from_matrix(rotation @ Rotation.from_euler("z", yaw).as_matrix()).as_quat(scalar_first=True)
        provider.command(now, "pelvis", current[0, provider.names.index("pelvis")], p["duration"], quaternion)
        return {"commanded": True, "target_episode_yaw_rad": yaw, "reference": p["reference"]}
    if primitive == "adapt_push_stance":
        obj, goal = [np.asarray(pose_for(name).position) for name in ("object", p.get("goal", "target"))]
        direction = goal[:2] - obj[:2]
        distance = np.linalg.norm(direction)
        if distance < .015:
            raise ValueError("Goal direction is degenerate")
        endpoint = goal.copy()
        endpoint[:2] += p["push_offset"] * direction / distance
        root = rotation.T @ (measured - provider.frame_origin)
        endpoint = rotation.T @ (endpoint - provider.frame_origin)
        error = endpoint[:2] - root[:2] - np.array([p["reach_x"], -.185])
        nominal_forward = p.get("nominal_forward", 0.)
        if np.linalg.norm(error) <= p["deadband"]:
            return {"commanded": False, "endpoint_error_xy_m": error.tolist()}
        shift = np.clip(p["gain"] * error, [-.06, -.055], [.03, .055])
        target = current[0, provider.names.index("pelvis")].copy()
        bounded = np.clip(root[:2] + shift, [nominal_forward - .06, -.055], [nominal_forward + .03, .055])
        target[:2] = (provider.frame_origin + rotation @ np.r_[bounded, 0.])[:2]
        provider.command(now, "pelvis", target, p["duration"])
        return {"commanded": True, "endpoint_error_xy_m": error.tolist(), "target_world_m": target.tolist()}
    if primitive == "navigate_waypoint":
        target = provider.frame_origin + rotation @ np.r_[p["position"], 0.]
        root = current[0, provider.names.index("pelvis")]
        target[2] = root[2]
        if np.linalg.norm(target[:2] - root[:2]) * 1.5 / p["duration"] > .22:
            raise ValueError("Navigation reference speed exceeds 0.22 m/s")
        delta = target[:2] - root[:2]
        yaw = np.arctan2(delta[1], delta[0])
        quaternion = Rotation.from_euler("z", yaw).as_quat(scalar_first=True) if np.linalg.norm(delta) > .03 else None
        provider.command(now, "pelvis", target, p["duration"], quaternion)
        return
    if primitive == "move_root_world":
        target = rotation @ np.asarray(p["position"]) + (provider.frame_origin if frame == "episode" else 0)
        body = "pelvis"
    elif primitive == "set_body_height":
        target = current[0, provider.names.index("pelvis")].copy()
        target[2] = p["height"]
        body = "pelvis"
    elif primitive == "move_hand_relative":
        reference = p["reference"]
        pose = pose_for(reference,p.get("max_pose_age",.25))
        target = np.asarray(pose.position) + rotation @ np.asarray(p["offset"])
    elif primitive == "move_hand_world":
        target = rotation @ np.asarray(p["position"]) + (provider.frame_origin if frame == "episode" else 0)
    elif primitive == "retract_hand":
        target = current[0, provider.names.index(body)] + rotation @ np.asarray(p["offset"])
    else:
        raise ValueError("Unsupported primitive")
    quaternion = p.get("quaternion_wxyz")
    if quaternion is not None and (frame == "episode" or p.get("offset_frame") == "goal"):
        quaternion = (Rotation.from_matrix(rotation)*Rotation.from_quat(quaternion, scalar_first=True)).as_quat(scalar_first=True)
    provider.command(now, body, target, p["duration"], quaternion)
