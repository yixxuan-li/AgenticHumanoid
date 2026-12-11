"""Conservative short-horizon navigation from one calibrated RGB-D frame."""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_skill_lab.perception.relative_target import camera_kinematic_state
from humanoid_skill_lab.perception.state_estimator import StateEstimator


@dataclass(frozen=True)
class NavigationDecision:
    status: str
    forward_m: float = 0.
    turn_rad: float = 0.
    blocked_headings: tuple[str, ...] = ()
    goal_range_m: float | None = None
    goal_bearing_rad: float | None = None


def estimate_floor(robot_model, camera_name, joint_names, observation, diagnostics=None, *, sample_stride=4):
    """Estimate up in the base frame and base height from the current depth."""
    if not observation.has_calibrated_depth():
        if diagnostics is not None:
            diagnostics["reason"] = "depth_unavailable"
        return None
    state, origin, rotation = camera_kinematic_state(robot_model, camera_name, joint_names, observation)
    depth = observation.depth[::sample_stride, ::sample_stride]
    y, x = np.nonzero(np.isfinite(depth) & (depth > .15) & (depth < 2.))
    z = depth[y, x]
    fx, fy = observation.intrinsics[0, 0], observation.intrinsics[1, 1]
    cx, cy = observation.intrinsics[:2, 2]
    optical = np.column_stack(
        ((sample_stride * x - cx) * z / fx, (sample_stride * y - cy) * z / fy, z))
    points = optical @ rotation.T + origin
    floor = points[(points[:, 0] > .45) & (points[:, 2] < -.35) & (points[:, 2] > -1.35)]
    if diagnostics is not None:
        diagnostics.update(depth_points=len(points), floor_candidates=len(floor))
    if len(floor) < 40:
        if diagnostics is not None:
            diagnostics["reason"] = "too_few_floor_candidates"
        return None
    # Require a broad plane, rather than attributing a nearby vertical
    # surface or isolated depth samples to the floor.
    rng = np.random.default_rng(0)
    triples = floor[rng.integers(len(floor), size=(48, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = (lengths > .01) & (np.abs(normals[:, 2]) > .70 * lengths)
    if not valid.any():
        # During large body tilt, accept a broader range of floor normals
        # only when the visible plane agrees with calibrated sole geometry.
        feet = [mujoco.mj_name2id(robot_model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")
                for side in ("left", "right")]
        soles = np.flatnonzero(np.isin(robot_model.geom_bodyid, feet)
                               & (robot_model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
        candidates = np.flatnonzero((lengths > .01) & (abs(normals[:, 2]) > .40 * lengths))
        if len(soles) and len(candidates):
            up_candidates = normals[candidates] / lengths[candidates, None]
            up_candidates *= np.sign(up_candidates[:, 2:3])
            offsets = np.einsum("ij,ij->i", triples[candidates, 0], up_candidates)
            sole_clearance = (state.geom_xpos[soles] @ up_candidates.T
                              - robot_model.geom_size[soles, 0, None] - offsets)
            nearest_sole = sole_clearance.min(axis=0)
            valid[candidates[abs(nearest_sole) <= .065]] = True
            if diagnostics is not None and valid.any():
                diagnostics["used_sole_plane_check"] = True
    if not valid.any():
        if diagnostics is not None:
            diagnostics["reason"] = "no_near_horizontal_plane"
        return None
    normals = normals[valid] / lengths[valid, None]
    offsets = np.einsum("ij,ij->i", normals, triples[valid, 0])
    inliers = abs(floor @ normals.T - offsets) < .015
    inside = floor[inliers[:, np.argmax(inliers.sum(axis=0))]]
    span = float(np.ptp(inside[:, 1]))
    if diagnostics is not None:
        diagnostics.update(plane_inliers=len(inside), lateral_span_m=span)
    if len(inside) < max(40, .25 * len(floor)) or span < .20:
        if diagnostics is not None:
            diagnostics["reason"] = "insufficient_plane_support"
        return None
    center = inside.mean(axis=0)
    _, _, vectors = np.linalg.svd(inside - center, full_matrices=False)
    up = vectors[-1] * np.sign(vectors[-1, 2])
    return up, float(-up @ center)


def decide_step(robot_model, camera_name, joint_names, observation, *, obstacle_pixels=None,
                preferred_turn_limit_rad=None, approach_radius_m=.30):
    """Find the goal and check the path in the same current RGB-D frame."""
    depth = observation.depth
    if not observation.has_calibrated_depth():
        return NavigationDecision("depth_unavailable")
    goal = StateEstimator("onboard_vision").update(observation).poses.get("target")
    if goal is None:
        return NavigationDecision("goal_unobserved")
    fx, fy = observation.intrinsics[0, 0], observation.intrinsics[1, 1]
    state, origin, rotation = camera_kinematic_state(robot_model, camera_name, joint_names, observation)
    goal_base = origin + rotation @ goal.position
    y, x = np.nonzero(np.isfinite(depth) & (depth > .1) & (depth < 3.))
    z = depth[y, x]
    cx, cy = observation.intrinsics[:2, 2]
    optical = np.column_stack(((x - cx) * z / fx, (y - cy) * z / fy, z))
    offsets = optical @ rotation.T
    height, width = depth.shape
    focal = height / (2 * np.tan(np.deg2rad(robot_model.camera(camera_name).fovy[0]) / 2))
    if not np.allclose([fx, fy, cx, cy], [focal, focal, (width - 1) / 2, (height - 1) / 2]):
        raise ValueError("Calibration render and observed camera intrinsics differ")
    # Render only the calibrated robot at the observed encoder positions.
    # Matching the depth renderer preserves thin visible meshes at silhouettes.
    with mujoco.Renderer(robot_model, height=height, width=width) as renderer:
        renderer.update_scene(state, camera=camera_name)
        renderer.enable_depth_rendering()
        predicted = renderer.render()[y, x]
    external = abs(predicted - z) > .015
    points = offsets[external] + origin
    floor = estimate_floor(robot_model, camera_name, joint_names, observation)
    if floor is None:
        return NavigationDecision("ground_unobserved")
    up, base_height = floor
    if up[2] < .70:
        return NavigationDecision("ground_tilt_exceeds_step_limit")
    axis = np.cross(up, [0., 0., 1.])
    norm = np.linalg.norm(axis)
    if norm > 1e-8:
        level = Rotation.from_rotvec(axis / norm * np.arctan2(norm, up[2]))
        points = level.apply(points)
        goal_base = level.apply(goal_base)
    pixels = None if obstacle_pixels is None else np.column_stack((y[external], x[external]))
    return choose_visible_step(points, goal_base[:2], pixels, obstacle_pixels, floor_height=-base_height,
                               preferred_turn_limit_rad=preferred_turn_limit_rad, approach_radius_m=approach_radius_m)


def choose_visible_step(points, goal_xy, pixels=None, obstacle_pixels=None, *, floor_height=None,
                        preferred_turn_limit_rad=None, approach_radius_m=.30):
    """Check three short swept footprints against current ground returns."""
    distance = float(np.linalg.norm(goal_xy))
    if not .24 <= approach_radius_m <= .30:
        raise ValueError("Approach radius must be in [0.24, 0.30] meters")
    if distance <= approach_radius_m:
        return NavigationDecision("arrived", goal_range_m=distance,
                                  goal_bearing_rad=float(np.arctan2(goal_xy[1], goal_xy[0])))
    bearing = float(np.arctan2(goal_xy[1], goal_xy[0]))
    if abs(bearing) > np.pi / 2:
        return NavigationDecision("goal_outside_forward_view")

    if floor_height is None:
        # Point-only callers estimate floor height from dense nearby returns.
        local = points[(points[:, 0] > .20) & (points[:, 0] < .95) & (abs(points[:, 1]) < .65), 2]
        floor_samples = local[(local < -.40) & (local > -1.1)]
        if len(floor_samples) < 40:
            return NavigationDecision("ground_unobserved")
        counts, edges = np.histogram(floor_samples, bins=35, range=(-1.1, -.4))
        peak = int(np.argmax(counts))
        if counts[peak] < 40:
            return NavigationDecision("ground_unobserved")
        floor_height = (edges[peak] + edges[peak + 1]) / 2.
    height = points[:, 2] - floor_height
    floor_points = abs(height) < .045

    offsets = np.array([0., -.30, .30])
    headings = np.clip(bearing + offsets, -.55, .55)
    if preferred_turn_limit_rad is not None:
        if not 0. <= preferred_turn_limit_rad <= .55:
            raise ValueError("Preferred turn limit must be in [0, 0.55] radians")
        preferred = float(np.clip(bearing, -preferred_turn_limit_rad, preferred_turn_limit_rad))
        if preferred != headings[0]:
            headings = np.r_[preferred, headings]
    reasons = []
    for heading in headings:
        forward = points[:, 0] * np.cos(heading) + points[:, 1] * np.sin(heading)
        lateral = -points[:, 0] * np.sin(heading) + points[:, 1] * np.cos(heading)
        obstacles_in_lane = ((forward > .20) & (forward < .72) & (abs(lateral) < .30)
                             & (height > .06) & (height < 1.35))
        obstacles = int(np.count_nonzero(obstacles_in_lane))
        if obstacle_pixels is not None:
            obstacle_pixels.append(pixels[obstacles_in_lane])
        if obstacles:
            reasons.append(f"obstacle_returns:{obstacles}")
            continue
        # Require ground in every tile of the forward footprint. Missing
        # depth, a drop, or an occluded lane does not count as free space.
        for step in (.20, .12, .06):
            rows, _, _ = np.histogram2d(forward[floor_points], lateral[floor_points],
                                        bins=(np.linspace(.20, .52 + step, 4), (-.30, -.10, .10, .30)))
            if np.all(rows >= 3):
                return NavigationDecision("step", forward_m=min(step, distance - approach_radius_m),
                                          turn_rad=float(heading), goal_range_m=distance,
                                          goal_bearing_rad=bearing)
        reasons.append(f"missing_ground_tiles:{int(np.count_nonzero(rows < 3))}")
    return NavigationDecision("no_observed_clearance", blocked_headings=tuple(reasons))
