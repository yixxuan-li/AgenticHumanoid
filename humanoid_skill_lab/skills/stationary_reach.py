"""Plan a stationary reach from the current onboard observation."""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import least_squares

from humanoid_skill_lab.perception.relative_target import camera_kinematic_state, camera_target_in_base
from humanoid_skill_lab.perception.state_estimator import StateEstimator


@dataclass(frozen=True)
class FinalGraspEstimate:
    timestamp: float
    surface: np.ndarray
    wrist_goal: np.ndarray
    wrist_quaternion: np.ndarray


def fit_round_target(points, camera_origin):
    """Fit a metric sphere to one current, segmented depth surface."""
    if len(points) < 40:
        return None
    origin = np.median(points, axis=0)
    centered = points - origin
    design = np.column_stack((2. * centered, np.ones(len(points))))
    squared = np.sum(centered ** 2, axis=1)
    solution, _, rank, singular = np.linalg.lstsq(design, squared, rcond=None)
    center = origin + solution[:3]
    distances = np.linalg.norm(points - center, axis=1)
    radius = np.median(distances)
    if (rank == 4 and singular[-1] >= .005 * singular[-2] and .024 <= radius <= .055
            and np.quantile(abs(distances - radius), .8) <= .007):
        return center, float(radius)
    # A partial view may constrain the surface but leave curvature ambiguous.
    # Use the nominal size of the round-object skill and demand a depth fit.
    radius = .039
    ray = origin - camera_origin
    ray /= max(np.linalg.norm(ray), 1e-8)
    center = least_squares(lambda c: np.linalg.norm(points - c, axis=1) - radius,
                           origin + radius * ray, loss="soft_l1", f_scale=.003).x
    if ((center - origin) @ ray < .010
            or np.quantile(abs(np.linalg.norm(points - center, axis=1) - radius), .8) > .007):
        return None
    return center, float(radius)


def wrist_path_depth_status(obs, origin, axes, start, centers, *, conflicts=None):
    """Screen a sampled wrist envelope against the current optical depth image."""
    if not obs.has_calibrated_depth():
        return "unobserved"
    radius = .035
    offsets = np.vstack((np.zeros(3), radius * np.eye(3), -radius * np.eye(3)))
    points = (np.asarray(centers)[:, None] + offsets).reshape(-1, 3)
    # Omit the volume the wrist already occupies at the current observation.
    points = points[np.linalg.norm(points - start, axis=1) > radius + .008]
    if not len(points):
        return "clear"
    optical = (points - origin) @ axes
    if np.any(optical[:, 2] <= .05):
        return "unobserved"
    projected = optical @ obs.intrinsics.T
    x, y = np.rint(projected[:, :2] / projected[:, 2:]).astype(int).T
    height, width = obs.depth.shape
    if np.any((x < 0) | (x >= width) | (y < 0) | (y >= height)):
        return "unobserved"
    depth = obs.depth[y, x]
    if not np.all(np.isfinite(depth) & (depth > .05)):
        return "unobserved"
    blocked = depth < optical[:, 2] + .008
    if conflicts is not None:
        conflicts.extend(zip(x[blocked], y[blocked], depth[blocked], optical[blocked, 2], strict=True))
    return "depth_conflict" if np.any(blocked) else "clear"


def check_occluded_finish(robot, camera_name, joint_names, obs, estimate):
    """Verify self-occlusion and a short swept wrist corridor with current RGB-D."""
    if estimate is None or not 0 < obs.timestamp - estimate.timestamp <= .30:
        return "stale"
    if not obs.has_calibrated_depth():
        return "missing_depth"
    state, origin, axes = camera_kinematic_state(robot, camera_name, joint_names, obs)
    wrist = state.xpos[robot.body("right_wrist_yaw_link").id]
    travel = estimate.wrist_goal - wrist
    distance = np.linalg.norm(travel)
    if distance > .055:
        return "too_far"

    def samples(points):
        optical = (points - origin) @ axes
        homogeneous = optical @ obs.intrinsics.T
        pixels = np.rint(homogeneous[:, :2] / np.maximum(homogeneous[:, 2:], 1e-8)).astype(int)
        height, width = obs.depth.shape
        inside = ((optical[:, 2] > 0.) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
                  & (pixels[:, 1] >= 0) & (pixels[:, 1] < height))
        depth = np.full(len(points), np.nan)
        depth[inside] = obs.depth[pixels[inside, 1], pixels[inside, 0]]
        return optical[:, 2], depth

    offsets = np.array([[0., 0., 0.], [.008, 0., 0.], [-.008, 0., 0.],
                        [0., .008, 0.], [0., -.008, 0.]])
    target_points = estimate.surface + offsets @ axes.T
    target_depth, measured = samples(target_points)
    if np.any(np.isfinite(measured) & (measured > target_depth + .025)):
        return "target_contradicted"
    mujoco.mj_comPos(robot, state)
    geom_id = np.empty(1, dtype=np.int32)
    visible_groups = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    arm = ("right_hand_", "right_wrist_", "right_elbow_")
    explained = 0
    for point, target_z, measured_z in zip(target_points, target_depth, measured, strict=True):
        if not .05 < measured_z < target_z - .006:
            continue
        ray = point - origin
        ray /= np.linalg.norm(ray)
        intersection = mujoco.mj_ray(robot, state, origin, ray, visible_groups, True, -1, geom_id)
        if intersection < 0.:
            continue
        body = robot.body(int(robot.geom_bodyid[geom_id[0]])).name
        explained += int(body.startswith(arm) and abs(intersection * (ray @ axes[:, 2]) - measured_z) <= .018)
    if explained < 4:
        return "occlusion_unverified"

    # Observe space on both sides of the short swept wrist path. The
    # occluded center is bounded by the calibrated hand and target rays.
    axis = travel / max(distance, 1e-8)
    side = np.cross(axis, axes[:, 2])
    side = axes[:, 0] if np.linalg.norm(side) < .1 else side / np.linalg.norm(side)
    stations = wrist + np.array([.33, .67, 1.])[:, None] * travel
    probes = np.concatenate((stations + .032 * side, stations - .032 * side))
    path_depth, measured = samples(probes)
    if not np.all(np.isfinite(measured) & (measured > .05) & (measured >= path_depth + .005)):
        return "clearance_unverified"
    return "verified"


def command_stationary_reach(
    base_reference, robot_model, camera_name, joint_names, observation,
    *, target_name="object", hand="right", duration=2.0, object_detector=None,
):
    """Send a wrist target to a reference provider initialized in the robot base frame."""
    if hand not in {"left", "right"}:
        raise ValueError("Expected a left or right hand")
    if not observation.has_calibrated_depth():
        raise ValueError("Reach planning needs calibrated, RGB-aligned depth")
    mask = object_detector(observation) if object_detector is not None else None
    belief = StateEstimator("onboard_vision").update(observation, object_mask=mask)
    detection = belief.poses.get(target_name)
    if detection is None:
        raise ValueError("Reach target is absent from the current RGB-D frame")
    target = camera_target_in_base(robot_model, camera_name, joint_names, observation, detection)
    base_reference.command(observation.timestamp, f"{hand}_wrist_yaw_link", target, duration)
    return target


def pinch_feedback(command, wrist, jacobian, rates, *, bias=(.015, 0., .008)):
    """Apply bounded Cartesian impedance around the calibrated pinch reference.

    Bias is a shared wrist correction in metres along robot axes. The default
    approximates observed encoder tracking error on successful pinches.
    """
    error = command + bias - wrist
    force = 500. * error - 18. * (jacobian @ rates)
    return jacobian.T @ np.clip(force, -8., 8.)
