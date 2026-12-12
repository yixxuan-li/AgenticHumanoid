"""Robot-side manipulation using only camera calibration and encoders."""

import numpy as np
from evaluate_onboard_cart_push import detect_handle
from scipy.spatial.transform import Rotation

from humanoid_skill_lab.perception.relative_target import camera_optical_in_base
from humanoid_skill_lab.skills.joint_lift import JointLift, blend


def segment(a, b, steps):
    return np.array([blend(a, b, (j + 1) / steps) for j in range(steps)])


def forward_clear(obs, origin, axes, handle):
    """Require positive depth evidence across the cart width at two heights."""
    for low, high, samples in ((-0.24, 0.0, 25), (-0.37, -0.29, 10)):
        points = handle + np.array(
            [
                [0.41, y, dz]
                for y in np.linspace(-0.19, 0.19, 13)
                for dz in np.linspace(low, high, samples)
            ]
        )
        optical = (points - origin) @ axes
        uv = optical @ obs.intrinsics.T
        if np.any(uv[:, 2] <= 0):
            return False
        x, y = np.rint(uv[:, :2] / uv[:, 2:]).astype(int).T
        height, width = obs.depth.shape
        if np.any((x < 0) | (x >= width) | (y < 0) | (y >= height)):
            return False
        depth = obs.depth[y, x]
        valid = np.isfinite(depth) & (depth > 0.05)
        margin = depth - optical[:, 2]
        if np.any(valid & (margin < 0.02)) or not np.all(
            valid.reshape(13, samples).sum(axis=1) >= 2
        ):
            return False
    return True


def push(cal, names, obs):
    origin, axes = camera_optical_in_base(cal, "head_rgbd", names, obs)
    import cv2

    hue, s, v = np.moveaxis(cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2HSV), -1, 0)
    mask = ((hue < 12) | (hue > 170)) & (s > 150) & (v > 60) & (obs.depth < 0.87)
    handle = detect_handle(obs, origin, axes, mask)
    if handle is None:
        return None, "handle_missing"
    if not forward_clear(obs, origin, axes, handle):
        return None, "no_feasible_corridor"
    q = np.array(obs.proprioception["joint_position"])
    ctrl = JointLift(cal, names, q)
    seed = np.array([0.13, -0.04, 0, -0.75, -0.51, 0.68, 0.88, -0.75, 0.35, 0.08])
    orientation = Rotation.from_euler("y", 1.24)
    commands = []
    prev = q.copy()
    for angles, n in [
        ([0, 0, 0, 0.85, -0.85, 0, 0.65, -0.15, 0, 0], 80),
        ([0, 0, 0, 0.35, -1.05, 0, -0.92, -0.35, 0, 0], 80),
    ]:
        pose = q.copy()
        pose[ctrl.idx] = angles
        commands.append(segment(prev, pose, n))
        prev = pose
    for x, z, n in [
        (-0.12, 0.30, 200),
        (-0.10, 0.19, 100),
        (-0.055, 0.19, 60),
        (0.105, 0.19, 240),
        (0.105, 0.19, 260),
    ]:
        seed, err = ctrl.solve(seed, handle + [x - 0.043, -0.01, z], orientation)
        if err > 0.012:
            return None, "unreachable"
        pose = q.copy()
        pose[ctrl.idx] = seed
        commands.append(segment(prev, pose, n))
        prev = pose
    ctrl.commands = np.concatenate(commands)
    return ctrl, None
