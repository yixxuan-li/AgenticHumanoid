"""Run a Dex3 tabletop rollout with RGB-D and encoder feedback."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
import sys

import mujoco
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares, nnls

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.perception.tabletop_color import raised_target, supported_center
from humanoid_skill_lab.perception.head_mount import add_dex3_head_camera
from humanoid_skill_lab.perception.onboard_camera import OnboardCamera
from humanoid_skill_lab.perception.relative_target import (
    camera_kinematic_state, camera_optical_in_base, camera_target_in_base,
)
from humanoid_skill_lab.perception.state_estimator import StateEstimator
from humanoid_skill_lab.skills.onboard_navigation import estimate_floor
from humanoid_skill_lab.skills.stationary_reach import (
    FinalGraspEstimate, check_occluded_finish, fit_round_target, wrist_path_depth_status,
)
from scene_reconstruction.scalebfm import ScaleBFM, build_robot_scene


class TwoPointControl:
    """Fixed ScaleBFM mode with optional wrist and pelvis references."""

    def __init__(self, robot, calibration, joint_names, initial, arm, output, *, cartesian_reference, mode=1):
        import torch

        torch.set_num_threads(2)
        source = ROOT / "vendor/ScaleBFM"
        self.policy = ScaleBFM(source, ROOT / "checkpoints/scalebfm_m.pt",
                               ROOT / "checkpoints/scalebfm_m_metadata.json",
                               robot.with_name("g1_29dof.xml"), output, device="cpu")
        if mode not in (0, 1, 2) or self.policy.mode_names[mode] != ("Pelvis-1", "UMI-2", "VR-3")[mode]:
            raise RuntimeError("Unexpected ScaleBFM mode mapping")
        self._mode = mode
        metadata = self.policy.metadata
        self.indices = np.array([joint_names.index(name) for name in metadata["joint_names"]])
        self.addresses = np.array([calibration.joint(name).qposadr[0] for name in joint_names])
        self.bodies = [calibration.body(name).id for name in metadata["selected_body_names"]]
        self.left = metadata["selected_body_names"].index("left_wrist_yaw_link")
        self.right = metadata["selected_body_names"].index("right_wrist_yaw_link")
        self.cartesian_reference = cartesian_reference
        self.arm_addresses = self.addresses[arm]
        self.calibration = calibration
        self.state = mujoco.MjData(calibration)
        self.state.qpos[:7] = [0., 0., 0., 1., 0., 0., 0.]
        self.state.qpos[self.addresses] = initial
        mujoco.mj_kinematics(calibration, self.state)
        left_body = self.bodies[self.left]
        self.left_position = self.state.xpos[left_body].copy()
        self.left_rotation = self.state.xquat[left_body].copy()
        right_body = self.bodies[self.right]
        self.right_position = self.state.xpos[right_body].copy()
        self.right_rotation = Rotation.from_quat(self.state.xquat[right_body], scalar_first=True)
        self.horizon = len(metadata["future_idx"])
        self.stiffness = np.asarray(metadata["stiffness"])
        self.damping = np.asarray(metadata["damping"])
        self.limit = np.asarray(metadata["torque_limit"])
        self.target = initial[self.indices].copy()
        self.updates = 0

    def update(self, encoders, rates, arm_reference, *, pelvis=None, attitude=(1., 0., 0., 0.),
               angular=(0., 0., 0.)):
        self.state.qpos[self.addresses] = encoders
        if not self.cartesian_reference:
            self.state.qpos[self.arm_addresses] = arm_reference
        mujoco.mj_kinematics(self.calibration, self.state)
        positions = self.state.xpos[self.bodies].copy()
        rotations = self.state.xquat[self.bodies].copy()
        positions[self.left] = self.left_position
        rotations[self.left] = self.left_rotation
        if self.cartesian_reference:
            positions[self.right] = self.right_position
            rotations[self.right] = self.right_rotation.as_quat(scalar_first=True)
        if pelvis is not None:
            if self._mode == 1:
                raise ValueError("Wrist mode cannot receive a pelvis command")
            positions[self.policy.metadata["selected_body_names"].index("pelvis")] = pelvis
        self.target, _ = self.policy.act(
            attitude, angular, encoders[self.indices], rates[self.indices],
            np.repeat(positions[None], self.horizon, axis=0),
            np.repeat(rotations[None], self.horizon, axis=0), mode=self._mode,
        )
        if not np.isfinite(self.target).all():
            raise RuntimeError("ScaleBFM produced a nonfinite target")
        self.updates += 1

    def command(self, position, orientation, *, max_step=.025):
        """Rate-limit the moving wrist reference in the calibrated base frame."""
        self.right_position, self.right_rotation = self._limit_pose(
            self.right_position, self.right_rotation, position, orientation, max_step=max_step)

    def command_left(self, position, orientation):
        rotation = Rotation.from_quat(self.left_rotation, scalar_first=True)
        self.left_position, rotation = self._limit_pose(self.left_position, rotation, position, orientation)
        self.left_rotation = rotation.as_quat(scalar_first=True)

    @staticmethod
    def _limit_pose(current, rotation, goal, orientation, *, max_step=.025):
        delta = goal - current
        turn = (orientation * rotation.inv()).as_rotvec()
        return (current + delta * min(1., max_step / max(np.linalg.norm(delta), 1e-8)),
                Rotation.from_rotvec(turn * min(1., .12 / max(np.linalg.norm(turn), 1e-8))) * rotation)

    def torque(self, encoders, rates):
        torque = self.stiffness * (self.target - encoders[self.indices]) - self.damping * rates[self.indices]
        return np.clip(torque, -self.limit, self.limit)


def fit_round_rgbd(obs, origin, axes, surface, optical_depth, object_mask=None):
    hue, sat, value = np.moveaxis(cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2HSV), -1, 0)
    red = ((hue < 12) | (hue > 170)) & (sat > 150) & (value > 60)
    foreground = red if object_mask is None else object_mask
    y, x = np.nonzero(foreground & np.isfinite(obs.depth) & (abs(obs.depth - optical_depth) < .042))
    z = obs.depth[y, x]
    k = obs.intrinsics
    local = np.column_stack(((x - k[0, 2]) * z / k[0, 0], (y - k[1, 2]) * z / k[1, 1], z))
    points = local @ axes.T + origin
    return fit_round_target(points[np.linalg.norm(points - surface, axis=1) < .065], origin)


def locate_flat_marker(obs, origin, axes, held_surface, object_mask=None):
    """Fit the requested square, allowing only depth-explained missing pixels."""
    hue, saturation, value = np.moveaxis(cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2HSV), -1, 0)
    green = ((hue > 35) & (hue < 85) & (saturation > 120) & (value > 40)
             & np.isfinite(obs.depth) & (obs.depth > .05) & (obs.depth < 3.))
    red = ((hue < 12) | (hue > 170)) & (saturation > 150) & (value > 60)
    if object_mask is not None:
        red = object_mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(green.astype(np.uint8))
    candidates = []
    k = obs.intrinsics
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] < 30:
            continue
        y, x = np.nonzero(labels == index)
        z = obs.depth[y, x]
        optical = np.column_stack(((x - k[0, 2]) * z / k[0, 0], (y - k[1, 2]) * z / k[1, 1], z))
        points = optical @ axes.T + origin
        height = np.median(points[:, 2])
        planar = abs(points[:, 2] - height) < .008
        if np.count_nonzero(planar) < .7 * len(points):
            continue
        center, size, angle = cv2.minAreaRect(points[planar, :2].astype(np.float32))
        if not (.050 < min(size) <= max(size) < .155 and .103 < max(size)):
            continue
        if np.linalg.norm(np.array([*center, height]) - held_surface) >= .55:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(points[planar, :2].astype(np.float32)))
        if .115 <= min(size) <= max(size) <= .146 and hull_area >= .68 * size[0] * size[1]:
            # All four sides are measured. A complete outline is stronger
            # evidence than the occlusion repair used for fragments.
            candidates.append((-100., -hull_area, np.array([*center, height])))
            continue
        missing = np.maximum(0., .13 - np.asarray(size)) / 2.
        grid = np.linspace(-.054, .054, 13)
        samples = np.column_stack([values.ravel() for values in np.meshgrid(grid, grid)])

        def check_pose(xy, basis, visible_fraction):
            base = np.column_stack((xy + samples @ basis.T, np.full(len(samples), height)))
            optical = (base - origin) @ axes
            projected = optical @ k.T
            if np.any(optical[:, 2] <= .05):
                return
            px, py = np.rint(projected[:, :2] / projected[:, 2:]).astype(int).T
            if np.any((px < 0) | (px >= green.shape[1]) | (py < 0) | (py >= green.shape[0])):
                return
            measured = obs.depth[py, px]
            foreground_margin = np.where(red[py, px], .003, .016)
            foreground = (np.isfinite(measured) & (measured > .05)
                          & (measured < optical[:, 2] - foreground_margin))
            matches = green[py, px] & (np.abs(measured - optical[:, 2]) <= .016)
            mismatch = np.count_nonzero(~(matches | foreground))
            if np.count_nonzero(matches) >= visible_fraction * len(samples) and mismatch <= .17 * len(samples):
                inset = (points[planar, :2] - xy) @ basis
                outside = np.mean(np.any(abs(inset) > .069, axis=1))
                candidates.append((mismatch + 120. * outside, -np.count_nonzero(matches), np.array([*xy, height])))

        for fallback in (False, True):
            baseline = len(candidates)
            angles = (-15., 0., 15.) if fallback else (0.,)
            for alteration in angles:
                direction = np.deg2rad(angle + alteration)
                basis = np.array([[np.cos(direction), -np.sin(direction)],
                                  [np.sin(direction), np.cos(direction)]])
                offsets_x = (-.025, -.012, 0., .012, .025) if fallback else (-missing[0], 0., missing[0])
                offsets_y = (-.025, -.012, 0., .012, .025) if fallback else (-missing[1], 0., missing[1])
                for dx in offsets_x:
                    for dy in offsets_y:
                        xy = np.asarray(center) + basis @ [dx, dy]
                        check_pose(xy, basis, .24 if fallback else .33)
            if len(candidates) > baseline:
                break
    return min(candidates, key=lambda item: item[:2])[2] if candidates else None


def evaluate_visibility(model, data, camera, body):
    """Inspect the failed frame after the controller has stopped."""
    mujoco.mj_forward(model, data)
    visible_pixels = None
    if camera.renderer is not None:
        camera.renderer.update_scene(data, camera=camera.cid, scene_option=camera.scene_option)
        camera.renderer.enable_segmentation_rendering()
        try:
            segmentation = camera.renderer.render()
        finally:
            camera.renderer.disable_segmentation_rendering()
        geoms = np.flatnonzero(model.geom_bodyid == body)
        visible = ((segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                   & np.isin(segmentation[..., 0], geoms))
        visible_pixels = int(visible.sum())
    center = data.cam_xmat[camera.cid].reshape(3, 3).T @ (
        data.xpos[body] - data.cam_xpos[camera.cid])
    center *= [1., -1., -1.]
    pixel = (camera.intrinsics @ center)[:2] / center[2] if center[2] > 0 else None
    in_frame = (pixel is not None and 0 <= pixel[0] < camera.width
                and 0 <= pixel[1] < camera.height)
    return {"visible_pixels": visible_pixels, "center_in_frame": bool(in_frame),
            "center_pixel": None if pixel is None else pixel.tolist()}


def observed_support_height(observation, origin, rotation, point, *, ignore_marker=False):
    depth = observation.depth[::3, ::3]
    valid = np.isfinite(depth) & (depth > .05) & (depth < 3.)
    if ignore_marker:
        hsv = cv2.cvtColor(np.ascontiguousarray(observation.rgb[::3, ::3]), cv2.COLOR_RGB2HSV)
        marker = (hsv[..., 0] > 35) & (hsv[..., 0] < 85) & (hsv[..., 1] > 120) & (hsv[..., 2] > 40)
        valid &= ~marker
    y, x = np.nonzero(valid)
    z = depth[y, x]
    fx, fy = observation.intrinsics[0, 0], observation.intrinsics[1, 1]
    cx, cy = observation.intrinsics[:2, 2]
    optical = np.column_stack(((3 * x - cx) * z / fx, (3 * y - cy) * z / fy, z))
    points = optical @ rotation.T + origin
    distance = np.linalg.norm(points[:, :2] - point[:2], axis=1)
    height = points[(distance > .055) & (distance < .18)
                    & (points[:, 2] < point[2] - .010) & (points[:, 2] > point[2] - .14), 2]
    if len(height) < 20:
        return None
    bins, edges = np.histogram(height, bins=26, range=(point[2] - .14, point[2] - .01))
    peak = int(np.argmax(bins))
    if bins[peak] < 20:
        return None
    if ignore_marker:
        plane = height[(height >= edges[peak]) & (height <= edges[peak + 1])]
        return float(np.median(plane))
    return float(edges[peak + 1])


def observed_cube_center(observation, origin, rotation, support):
    hsv = cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2HSV)
    red = ((hsv[..., 0] < 12) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 150) & (hsv[..., 2] > 60)
    depth = observation.depth
    y, x = np.nonzero(red & np.isfinite(depth) & (depth > .05) & (depth < 3.))
    if len(x) < 30:
        return None
    z = depth[y, x]
    fx, fy = observation.intrinsics[0, 0], observation.intrinsics[1, 1]
    cx, cy = observation.intrinsics[:2, 2]
    optical = np.column_stack(((x - cx) * z / fx, (y - cy) * z / fy, z))
    points = optical @ rotation.T + origin
    if support is None:
        support = float(np.quantile(points[:, 2], .07))
    top_z = float(np.quantile(points[:, 2], .93))
    top = points[abs(points[:, 2] - top_z) < .005]
    if len(top) < 20 or not .025 < top_z - support < .15:
        return None
    center, extent, angle = cv2.minAreaRect(top[:, :2].astype(np.float32))
    if min(extent) < .018 or max(extent) > .15:
        return None
    return (np.array([*center, (top_z + support) / 2.]), np.deg2rad(angle),
            np.array([*extent, top_z - support]) / 2.)


def observed_marker_center(observation, origin, rotation, *, require_square=False, detected_center=None):
    """Fit the marker outline on its observed plane instead of its pixel median."""
    hsv = cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2HSV)
    green = (hsv[..., 0] > 35) & (hsv[..., 0] < 85) & (hsv[..., 1] > 120) & (hsv[..., 2] > 40)
    depth = observation.depth
    y, x = np.nonzero(green & np.isfinite(depth) & (depth > .05) & (depth < 3.))
    if len(x) < 30:
        return None
    z = depth[y, x]
    fx, fy = observation.intrinsics[0, 0], observation.intrinsics[1, 1]
    cx, cy = observation.intrinsics[:2, 2]
    points = np.column_stack(((x - cx) * z / fx, (y - cy) * z / fy, z)) @ rotation.T + origin
    plane_height = np.median(points[:, 2])
    if detected_center is not None:
        points = points[np.linalg.norm(points[:, :2] - detected_center[:2], axis=1) < .18]
        if len(points) < 30:
            return None
        candidate_heights = np.quantile(points[:, 2], [.1, .25, .5, .75, .9])
        support = (abs(points[:, 2, None] - candidate_heights) < .006).sum(axis=0)
        plane_height = candidate_heights[np.argmax(support)]
    plane = points[abs(points[:, 2] - plane_height) < .006]
    if len(plane) < 30:
        return None
    center, size, angle = cv2.minAreaRect(plane[:, :2].astype(np.float32))
    if min(size) < .045 or max(size) > .20:
        return None
    if require_square and min(size) < .8 * max(size):
        return None
    return np.array([*center, plane_height]), np.asarray(size) / 2., np.deg2rad(angle)


def held_center_from_face(observation, origin, rotation, finger_centers):
    """Combine a visible side plane with current encoder-derived finger separation."""
    hsv = cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2HSV)
    depth = observation.depth
    red = ((hsv[..., 0] < 12) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 150) & (hsv[..., 2] > 60)
    y, x = np.nonzero(red & np.isfinite(depth) & (depth > .05) & (depth < 3.))
    if len(x) < 25:
        return None
    z = depth[y, x]
    fx, fy = observation.intrinsics[0, 0], observation.intrinsics[1, 1]
    cx, cy = observation.intrinsics[:2, 2]
    points = np.column_stack(((x - cx) * z / fx, (y - cy) * z / fy, z)) @ rotation.T + origin
    pinch = finger_centers.mean(axis=0)
    points = points[np.linalg.norm(points - pinch, axis=1) < .11]
    if len(points) < 25:
        return None
    center = np.median(points, axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    normal = axes[-1]
    residual = abs((points - center) @ normal)
    if abs(normal[2]) > .45 or np.median(residual) > .008:
        return None
    if normal @ (origin - center) < 0:
        normal = -normal
    separation = abs((finger_centers[0] - finger_centers[1]) @ normal)
    if not .025 < separation < .13:
        return None
    return center - .5 * separation * normal


def register_cube(observation, origin, rotation, seed, allow_tilt=False, *, seed_is_center=False,
                  center_prior_weight=.05):
    """Fit an 80 mm task cube to visible depth rays."""
    hsv = cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2HSV)
    depth = observation.depth
    mask = ((hsv[..., 0] < 12) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 150) & (hsv[..., 2] > 60)
    y, x = np.nonzero(mask & np.isfinite(depth) & (depth > .05) & (depth < 3.))
    if len(x) < 40:
        return None
    stride = max(1, len(x) // 160)
    x, y = x[::stride], y[::stride]
    z = depth[y, x]
    fx, fy = observation.intrinsics[0, 0], observation.intrinsics[1, 1]
    cx, cy = observation.intrinsics[:2, 2]
    directions = np.column_stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(z))) @ rotation.T
    initial = seed
    if not seed_is_center:
        inward = seed - origin
        initial = seed + .035 * inward / np.linalg.norm(inward)
    prior_weight = center_prior_weight if seed_is_center else .05

    def residual(parameters):
        center = parameters[:3]
        inverse = (Rotation.from_euler("xyz", parameters[3:]).inv() if allow_tilt
                   else Rotation.from_euler("z", -parameters[3]))
        local_origin = inverse.apply(origin - center)
        rays = inverse.apply(directions)
        # Compare observed surfaces with the first visible cuboid face.
        rays = np.where(abs(rays) < 1e-7, 1e-7, rays)
        a, b = (-.04 - local_origin) / rays, (.04 - local_origin) / rays
        near = np.minimum(a, b).max(axis=1)
        far = np.maximum(a, b).min(axis=1)
        # The second term rejects geometries whose projection misses the ray.
        return np.r_[np.clip(near - z, -.15, .15),
                     np.clip(near - far, 0., .15), prior_weight * (center - initial)]

    lower_rotation = [-.8, -.8, -np.pi] if allow_tilt else [-np.pi]
    upper_rotation = [.8, .8, np.pi] if allow_tilt else [np.pi]
    fits = [least_squares(residual, [*initial, *([0., 0., yaw] if allow_tilt else [yaw])],
                          max_nfev=32, loss="soft_l1", f_scale=.004,
                          bounds=([*(seed - .09), *lower_rotation],
                                  [*(seed + .09), *upper_rotation]))
            for yaw in (0., np.pi / 4)]
    best = min(fits, key=lambda fit: fit.cost)
    error = residual(best.x)[:len(z)]
    if np.median(abs(error)) >= .008:
        return None
    angles = best.x[3:] if allow_tilt else [0., 0., best.x[3]]
    return best.x[:3], Rotation.from_euler("xyz", angles)


def clear_open_descent(vertices, wrist_rotation, wrist_target, cube_center, cube_yaw, halfsize):
    """Sample the calibrated open hand against the observed cuboid."""
    cube_frame = Rotation.from_euler("z", cube_yaw).inv()
    hand = wrist_rotation.apply(vertices)
    box_halfsize = halfsize + .003
    # Prefer a centered grasp, and keep the candidate offset small enough
    # that it can still approach the opposed faces at closure.
    for offset in (0., .015, -.015, .028, -.028):
        candidate = wrist_target + [0., offset, 0.]
        clear = True
        for height in np.linspace(0., .11, 12):
            local = cube_frame.apply(hand + candidate + [0., 0., height] - cube_center)
            if np.any(np.all(abs(local) <= box_halfsize, axis=1)):
                clear = False
                break
        if clear:
            return candidate
    return None


def run(output, palm_yaw_deg=0., wrist_standoff_m=.10, fingertip_target=False,
        high_resolution=False, tabletop_clearance=False, reach_increment=.025, arm_gain=35.,
        preclosure=0., fit_top=False, partial_face=False, encoder_lift=False, thumb_delay=0.,
        lift_ramp=0., align_faces=False, slew_alignment=False, screen_descent=False,
        detour_descent=False, case="nominal", reveal_marker=False, thumb_base=0.,
        grasp_pitch=0., middle_curl=1., visual_place=False, fit_held=False, pinch_place=False,
        fit_marker=False, fit_held_face=False, inspect_held=False, register_held=False,
        register_tilt=False, staged_place=False, grip_gate=False, place_gain=1.,
        hold_transfer_height=False, corner_descent=False, retry_alignment=False,
        smooth_place=False, transfer_yaw=0., index_curl=1., grasp_shift_y=0.,
        register_approach=False, choose_wrist=False, footprint_release=False, footprint_window=False,
        steady_footprint=False, descent_votes=4, align_placement_yaw=False, place_seconds=4.,
        descent_grace=0., level_held=False, guard_descent=False, retreat_descent=False,
        isolate_support=False, transfer_index_relief=0., yaw_near_marker=False,
        recover_index_support=False,
        footprint_yaw=False, placement_yaw_limit=.25, free_standing=False, stance_feedback=False,
        approach_lift=0., mesh_descent=False, screen_grasp_endpoint=False, route_grasp=False,
        rank_closure=False, stabilize_grasp_choice=False, opposed_closure=False,
        center_contacts=False, measured_closure=False, settle_filter_seconds=0.,
        preserve_lift_wrist=False, closure_proxy_margin=.003, lower_grasp_candidates=False, closure_ramp=.65,
        latch_pinch=False, pinch_preload=0., two_finger_target=False, registered_sweep=False,
        placement_hover_gap=0., descent_gain=1., fast_place_observation=False,
        hold_release_confirmation=False, near_surface_step=.004, slow_descent_gap=.035, slip_preload=0.,
        held_center_prior_weight=.05,
        descent_orientation_weight=.04, center_rotation_compensation=False, level_before_descent=False,
        scale_descent_speed=False, anchor_descent_xy=False, preserve_descent_wrist=False,
        encoder_lift_height=.12, hover_raise_deadband=0., level_placement_geometry=False,
        match_contact_height=0., registered_sweep_fallback=False, reverse_occluded_reach=False,
        reach_visibility_score=False, fit_marker_in_floor_frame=False, require_square_marker=False,
        raise_for_marker_fit=False, dominant_marker_plane=False, centered_footprint_yaw=False,
        tilt_for_footprint=0., placement_smoothing_gain=.35, direct_aligned_descent=False,
        prioritize_footprint_axis=False, sweep_support_clearance=False, settle_grasp_wrist=False,
        scene=None, configure_fixture=None, task="pick_place", plan_task=None, record_frame=None,
        shaded_robot=False, object_body="env_cube", object_vertices=None, hybrid_camera_factory=None,
        keep_target_visible=False, scalebfm_mode=None, cartesian_wrist_reference=False, occluded_finish=False,
        active_view_retry=False, depth_trajectory=False, side_grasp=0, depth_prefix=False,
        depth_detour=False, index_pinch=False, level_pinch=False, level_place=False, object_detector=None,
        gentle_transfer=False, reach_lean=False, target_color=None, pinch_feedback=None, adapt_feedback=False, brake_feedback=None):
    output.mkdir(parents=True, exist_ok=True)
    if scalebfm_mode is not None and (scalebfm_mode != 1 or free_standing):
        raise ValueError("ScaleBFM mode 1 requires the level, fixed-base fixture")
    if cartesian_wrist_reference and scalebfm_mode != 1:
        raise ValueError("Cartesian wrist references require ScaleBFM mode 1")
    robot = ROOT / "vendor/ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof_dex3.xml"

    def fixture(spec):
        spec.body("pelvis").pos = [0, 0, .76]
        if configure_fixture is not None:
            configure_fixture(spec)
        if not free_standing:
            spec.add_equality(name="base_fixture", type=mujoco.mjtEq.mjEQ_WELD,
                              objtype=mujoco.mjtObj.mjOBJ_BODY, name1="pelvis")
        # Benchmark perturbations are applied before the sensor starts.
        if case == "shifted_object":
            spec.body(object_body).pos[1] += .045
        elif case == "shifted_marker":
            spec.body("env_target").pos[1] -= .045
        elif case == "hidden_object" and object_body == "env_cube":
            spec.geom("env_cube_geom").rgba = [.35, .35, .35, 0.]
            spec.geom("env_cube_geom").material = ""

    model = build_robot_scene(robot, scene or ROOT / "humanoid_skill_lab/scenes/tabletop.xml",
                              output / "fixture.xml", head_camera=True, configure=fixture,
                              realistic_robot=shaded_robot)
    calibration_spec = mujoco.MjSpec.from_file(str(robot))
    calibration_spec.delete(calibration_spec.geom("floor"))
    add_dex3_head_camera(calibration_spec)
    calibration = calibration_spec.compile()
    data = mujoco.MjData(model)
    kinematics = mujoco.MjData(calibration)
    kinematics.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    joints = model.actuator_trnid[:, 0]
    names = [model.joint(int(joint)).name for joint in joints]
    encoder_addresses = model.jnt_qposadr[joints]
    calibrated_joints = np.array([calibration.joint(name).id for name in names])
    addresses = calibration.jnt_qposadr[calibrated_joints]
    arm = np.array([index for index, name in enumerate(names)
                    if name.startswith(("right_shoulder", "right_elbow", "right_wrist"))])
    wrist = model.body("right_wrist_yaw_link").id
    calibrated_wrist = calibration.body("right_wrist_yaw_link").id
    velocity_indices = calibration.jnt_dofadr[calibrated_joints[arm]]
    gravity_torque = np.zeros(calibration.nv)
    initial = np.zeros(len(names))
    initial[names.index("right_elbow_joint")] = .8
    pelvis = model.body("pelvis").id
    calibrated_pelvis = calibration.body("pelvis").id
    floor_updates = 0
    floor_failure = None
    fall_time = None
    peak_stance_acceleration = 0.
    previous_com_offset = None
    previous_support_soles = ()
    unsupported_stance_steps = 0
    relative_com_velocity = np.zeros(2)
    standing_attitude = Rotation.identity()
    if free_standing:
        meta = json.loads((ROOT / "checkpoints/scalebfm_m_metadata.json").read_text())
        defaults = dict(zip(meta["joint_names"], meta["default_dof_pos"], strict=True))
        legs = np.array([i for i, name in enumerate(names)
                         if name.startswith(("left_hip", "right_hip", "left_knee", "right_knee",
                                             "left_ankle", "right_ankle"))])
        initial[legs] = [defaults[names[i]] for i in legs]
        data.qpos[encoder_addresses] = initial
        mujoco.mj_forward(model, data)
        foot_bodies = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        soles = np.flatnonzero(np.isin(model.geom_bodyid, foot_bodies)
                               & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
        contact_z = np.min(data.geom_xpos[soles, 2] - model.geom_size[soles, 0])
        calibrated_feet = [calibration.body(model.body(body).name).id for body in foot_bodies]
        soles = np.flatnonzero(np.isin(calibration.geom_bodyid, calibrated_feet)
                               & (calibration.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
        data.qpos[2] += .002 - contact_z
        initial_root = data.qpos[:3].copy()
        standing_jacobian = np.zeros((3, calibration.nv))
        robot_weight = -model.opt.gravity[2] * calibration.body_subtreemass[calibrated_pelvis]
        leg_dofs = calibration.jnt_dofadr[calibrated_joints[legs]]
    two_point = None
    if scalebfm_mode == 1:
        metadata = json.loads((ROOT / "checkpoints/scalebfm_m_metadata.json").read_text())
        for name, position in zip(metadata["joint_names"], metadata["default_dof_pos"], strict=True):
            initial[names.index(name)] = position
        initial[names.index("right_elbow_joint")] = .8
        two_point = TwoPointControl(robot, calibration, names, initial, arm, output,
                                    cartesian_reference=cartesian_wrist_reference)
        policy_ticks = round(.02 / model.opt.timestep)
        next_policy_update = 0.
    data.qpos[encoder_addresses] = initial
    mujoco.mj_forward(model, data)
    width, height = (640, 480) if high_resolution else (320, 240)
    scene_option = mujoco.MjvOption()
    if shaded_robot:
        scene_option.geomgroup[3] = 0
    hybrid_renderer = (hybrid_camera_factory(model, data, "head_rgbd", (width, height))
                       if hybrid_camera_factory is not None else None)
    camera = OnboardCamera(model, width=width, height=height, camera_name="head_rgbd",
                           joint_names=names, scene_option=scene_option, hybrid_renderer=hybrid_renderer)
    estimator = StateEstimator("onboard_vision", connected_regions=keep_target_visible)
    close_values = {"thumb_0": thumb_base, "thumb_1": -.8, "thumb_2": -1.5, "index_0": 1., "index_1": 1.2,
                    "middle_0": 1., "middle_1": 1.2}
    closed = initial.copy()
    for name, value in close_values.items():
        closed[names.index(f"right_hand_{name}_joint")] = value
    thumb_mask = np.array([name.startswith("right_hand_thumb") for name in names])
    goals = initial.copy()
    previous_encoders = initial.copy()
    filtered_arm_velocity = np.zeros(len(arm))
    settle_alpha = (1. - np.exp(-model.opt.timestep / settle_filter_seconds)
                    if settle_filter_seconds else 1.)
    cube = model.body(object_body).id
    marker = model.body("env_target").id
    marker_visual = model.geom("env_target_visual").id
    support_geoms = ({model.geom("env_calibrated_desk_top").id} if configure_fixture is not None
                     else set(np.flatnonzero(model.geom_bodyid == model.body("env_table").id)))
    first_place_table_contact = None
    last_place_bilateral_contact = None
    initial_height = float(data.xpos[cube, 2])
    cube_dof = int(model.jnt_dofadr[model.body_jntadr[cube]])
    final_release_rest_steps = 0
    release_steps = 0
    release_start_cube_offset = None
    hand_bodies = {body for body in range(model.nbody)
                   if model.body(body).name.startswith("right_hand_")}
    contact_steps = 0
    phase_contacts = Counter()
    opposed_contacts = Counter()
    facing_contacts = Counter()
    most_opposed_normal_dot = {}
    peak_contact_normal_n = {}
    contact_force = np.empty(6)
    lift_trace = []
    placement_estimate_trace = []
    lift_start_wrist_z = None
    lift_wrist_rotation = None
    peak_wrist_lift = 0.
    reach_error = None
    reach_error_xyz = None
    reach_limits = []
    reach_solution_error = None
    reach_command_gap = None
    reach_saturation = Counter()
    reach_collisions = Counter()
    arm_bodies = {int(model.jnt_bodyid[joints[i]]) for i in arm} | hand_bodies
    max_lift = 0.
    hold_steps = 0
    held_contact_steps = 0
    feedback_gain = 1.
    feedback_braking = False
    longest_hold = 0
    first_failure = None
    top_fit_updates = 0
    face_alignment_updates = 0
    commanded_alignment = 0.
    screened_updates = 0
    detour_updates = 0
    rejected_grasp_endpoints = 0
    grasp_route_updates = 0
    predicted_opposed_updates = 0
    previous_grasp_choice = None
    grasp_choice_changes = 0
    closure_prediction_misses = 0
    alternative_wrist_updates = 0
    partial_face_updates = 0
    failure_visibility = None
    settled_frames = 0
    grasp_wrist_hold_updates = 0
    lift_goal = None
    reveal_goal = None
    inspection_goal = None
    reveal_updates = 0
    aligned_place_frames = 0
    footprint_fit_updates = 0
    place_observation_ticks = 5 if fast_place_observation else 10
    place_update_fraction = place_observation_ticks / 10
    place_smoothing_gain = 1. - (1. - placement_smoothing_gain) ** place_update_fraction
    place_confirm_frames = 1 + 30 // place_observation_ticks
    footprint_history = deque(maxlen=1 + 50 // place_observation_ticks)
    placement_yaw_command = 0.
    placement_yaw_updates = 0
    cube_corners = .04 * np.array(list(np.ndindex(2, 2, 2))) * 2 - .04
    yaw_samples = np.linspace(-.25, .25, 21)
    yaw_rotations = tuple(Rotation.from_euler("z", angle) for angle in yaw_samples)
    place_servo_updates = 0
    reach_waist_active = False
    place_waist_pitch = 0.
    place_waist_index = names.index("waist_pitch_joint") if level_place or reach_lean else None
    held_fit_updates = 0
    pinch_updates = 0
    marker_fit_updates = 0
    marker_fit_recovery_updates = 0
    footprint_tilt_updates = 0
    held_face_updates = 0
    registration_updates = 0
    approach_registration_updates = 0
    registered_sweep_updates = 0
    if pinch_place or fit_held_face or register_held:
        grip_links = [model.body(f"right_hand_{name}_link").id for name in ("thumb_2", "middle_1")]
        calibrated_links = [calibration.body(model.body(link).name).id for link in grip_links]
        grip_geoms = [np.flatnonzero((calibration.geom_bodyid == link)
                                    & (calibration.geom_contype != 0))[0]
                      for link in calibrated_links]
    last_place_delta = None
    place_descent = False
    entered_descent = False
    low_corner_updates = 0
    placement_retries = 0
    grip_loss_samples = 0
    grip_gate_samples = 0
    grip_gate_errors = None
    horizontal_frames = 0
    transfer_wrist_height = None
    commanded_place_wrist = None
    descent_anchor_xy = None
    descent_wrist_rotation = None
    initial_cube_in_wrist = None
    placement_preload_active = False
    index_recovery = 0.
    index_recovery_updates = 0
    placement_preload_updates = 0
    peak_cube_slip = 0.
    placement_grip_trace = []
    closure_trace = []
    reach_trace = []
    screened_arm_commands = deque(maxlen=12)
    visible_arm_commands = deque(maxlen=12)
    visibility_recovery_updates = 0
    visibility_reacquisitions = 0
    visibility_blocked_candidates = 0
    recovering_visibility = False
    grasp_estimate = None
    occlusion_checks = Counter()
    occluded_yaws = set()
    depth_trajectory_checks = Counter()
    side_fit_checks = Counter()
    last_visible_reach_yaw = None
    approach_phases = {"pregrasp", "above_object", "reach"}
    visibility_geom_groups = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    reach_reversal_updates = 0
    mesh_escape_updates = 0
    palm_down = (Rotation.from_euler("y", grasp_pitch)
                 * Rotation.from_euler("z", palm_yaw_deg, degrees=True)
                 * Rotation.from_matrix([[1, 0, 0], [0, 0, 1], [0, -1, 0]]))
    grasp_offset = np.array([-wrist_standoff_m, 0., .070])
    if fingertip_target:
        # Palm-relative pinch center at the middle of the commanded closure.
        kinematics.qpos[addresses] = (initial + closed) / 2.
        mujoco.mj_kinematics(calibration, kinematics)
        fingertips = [calibration.body(f"right_hand_{name}_link").id
                      for name in ("thumb_2", "index_1", "middle_1")]
        thumb, index, middle = kinematics.xpos[fingertips]
        opposing_finger = index if index_pinch else middle if two_finger_target else (index + middle) / 2.
        if level_pinch:
            # Use the actual distal collision meshes for the pinch reference.
            # The link origins can be several centimetres from finger pads.
            pad_clouds = []
            for body in fingertips[:2]:
                geom = np.flatnonzero((calibration.geom_bodyid == body)
                                     & (calibration.geom_contype != 0))[0]
                mesh = calibration.geom_dataid[geom]
                start = calibration.mesh_vertadr[mesh]
                vertices = calibration.mesh_vert[start:start + calibration.mesh_vertnum[mesh]]
                pad_clouds.append(vertices @ kinematics.geom_xmat[geom].reshape(3, 3).T
                                  + kinematics.geom_xpos[geom])
            axis = pad_clouds[1].mean(axis=0) - pad_clouds[0].mean(axis=0)
            axis /= np.linalg.norm(axis)
            pads = []
            for cloud, direction in zip(pad_clouds, (axis, -axis), strict=True):
                projection = cloud @ direction
                pads.append(cloud[projection >= np.quantile(projection, .85)].mean(axis=0))
            thumb, opposing_finger = pads
        pinch = (thumb + opposing_finger) / 2.
        wrist_rotation = Rotation.from_matrix(kinematics.xmat[calibrated_wrist].reshape(3, 3))
        if level_pinch:
            pinch_axis = palm_down.apply(wrist_rotation.inv().apply(thumb - opposing_finger))
            horizontal = pinch_axis.copy()
            horizontal[2] = 0.
            normal = np.cross(pinch_axis, horizontal)
            magnitude = np.linalg.norm(normal)
            if magnitude > 1e-8:
                tilt = np.arctan2(magnitude, pinch_axis @ horizontal)
                palm_down = Rotation.from_rotvec(normal * min(tilt, .45) / magnitude) * palm_down
        grasp_offset = -palm_down.apply(wrist_rotation.inv().apply(pinch - kinematics.xpos[calibrated_wrist]))
        closing_axis = palm_down.apply(wrist_rotation.inv().apply(thumb - opposing_finger))
        closing_yaw = np.arctan2(closing_axis[1], closing_axis[0])
    if tabletop_clearance:
        kinematics.qpos[addresses] = initial + preclosure * (closed - initial)
        mujoco.mj_kinematics(calibration, kinematics)
        tip_names = ("thumb_2", "middle_1", "index_1") if grasp_pitch else ("thumb_2",)
        tip_bodies = [calibration.body(f"right_hand_{name}_link").id for name in tip_names]
        tip_geoms = np.flatnonzero(np.isin(calibration.geom_bodyid, tip_bodies) & (calibration.geom_contype != 0))
        wrist_rotation = Rotation.from_matrix(kinematics.xmat[calibrated_wrist].reshape(3, 3))
        lowest_tip = np.inf
        for geom in tip_geoms:
            mesh = calibration.geom_dataid[geom]
            start = calibration.mesh_vertadr[mesh]
            vertices = calibration.mesh_vert[start:start + calibration.mesh_vertnum[mesh]]
            points = vertices @ kinematics.geom_xmat[geom].reshape(3, 3).T + kinematics.geom_xpos[geom]
            wrist_points = wrist_rotation.inv().apply(points - kinematics.xpos[calibrated_wrist])
            lowest_tip = min(lowest_tip, float(palm_down.apply(wrist_points)[:, 2].min()))
    if screen_descent:
        kinematics.qpos[addresses] = initial + preclosure * (closed - initial)
        mujoco.mj_kinematics(calibration, kinematics)
        wrist_inverse = Rotation.from_matrix(kinematics.xmat[calibrated_wrist].reshape(3, 3)).inv()
        patches = []
        calibrated_hand_bodies = [calibration.body(model.body(body).name).id for body in hand_bodies]
        for geom in np.flatnonzero(np.isin(calibration.geom_bodyid, calibrated_hand_bodies) & (calibration.geom_contype != 0)):
            mesh = calibration.geom_dataid[geom]
            if calibration.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                start = calibration.mesh_vertadr[mesh]
                vertices = calibration.mesh_vert[start:start + calibration.mesh_vertnum[mesh]]
            elif calibration.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
                axes = [np.linspace(-size, size, 3) for size in calibration.geom_size[geom]]
                vertices = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 3)
            else:
                continue
            points = vertices @ kinematics.geom_xmat[geom].reshape(3, 3).T + kinematics.geom_xpos[geom]
            patches.append(wrist_inverse.apply(points - kinematics.xpos[calibrated_wrist]))
        open_hand_vertices = np.concatenate(patches)
    reach_support_height = None
    support_sweep_rejections = 0
    support_escape_updates = 0
    if mesh_descent or register_held:
        collision_spec = mujoco.MjSpec.from_file(str(robot))
        observed_box = collision_spec.worldbody.add_body(name="observed_cube", mocap=True)
        observed_box.add_geom(name="observed_cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                              size=[.04, .04, .04])
        collision_model = collision_spec.compile()
        collision_state = mujoco.MjData(collision_model)
        collision_state.qpos[:7] = [0., 0., 0., 1., 0., 0., 0.]
        collision_addresses = [int(collision_model.joint(name).qposadr[0]) for name in names]
        collision_arm_addresses = np.asarray(collision_addresses)[arm]
        cube_proxy = collision_model.geom("observed_cube_geom").id
        cube_proxy_mocap = collision_model.body_mocapid[collision_model.body("observed_cube").id]
        collision_hand_bodies = [collision_model.body(model.body(body).name).id for body in hand_bodies]
        collision_hand_geoms = np.flatnonzero(
            np.isin(collision_model.geom_bodyid, collision_hand_bodies) & (collision_model.geom_contype != 0))
        collision_wrist = collision_model.body("right_wrist_yaw_link").id
        if register_held:
            collision_grip_geoms = []
            for link in grip_links:
                body = collision_model.body(model.body(link).name).id
                collision_grip_geoms.append(
                    int(np.flatnonzero((collision_model.geom_bodyid == body)
                                       & (collision_model.geom_contype != 0))[0]))
        if reach_visibility_score:
            collision_model.geom_group[:] = 0
            collision_model.geom_group[collision_hand_geoms] = 1
            hand_ray_group = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)

        def hand_minimum_z():
            wrist_height = collision_state.xpos[collision_wrist, 2]
            wrist_vertical = collision_state.xmat[collision_wrist].reshape(3, 3)[2]
            return wrist_height + float((open_hand_vertices @ wrist_vertical).min())

        def mesh_pose_clear(joint_positions, floor_height=None):
            nonlocal support_sweep_rejections
            collision_state.qpos[collision_arm_addresses] = joint_positions
            mujoco.mj_kinematics(collision_model, collision_state)
            if floor_height is not None and collision_state.xpos[collision_wrist, 2] < floor_height:
                return False
            if sweep_support_clearance and reach_support_height is not None:
                if hand_minimum_z() < reach_support_height + .006:
                    support_sweep_rejections += 1
                    return False
            return all(mujoco.mj_geomDistance(collision_model, collision_state, int(geom),
                                              cube_proxy, .004, None) >= .001
                       for geom in collision_hand_geoms)

        def mesh_segment_clear(start, finish, floor_height):
            steps = max(1, int(np.ceil(np.max(abs(finish - start)) / .04)))
            return all(mesh_pose_clear(start + (finish - start) * (i / steps), floor_height)
                       for i in range(1, steps + 1))

        def mesh_retreat_clear(start, finish):
            nonlocal support_escape_updates
            previous = None
            initial_clearance = None
            initial_height = None
            initial_hand_z = previous_hand_z = None
            support_limit = (reach_support_height + .006
                             if sweep_support_clearance and reach_support_height is not None else None)
            for fraction in np.linspace(0., 1., 9):
                collision_state.qpos[collision_arm_addresses] = start + fraction * (finish - start)
                mujoco.mj_kinematics(collision_model, collision_state)
                wrist_height = collision_state.xpos[collision_wrist, 2]
                distances = np.array([mujoco.mj_geomDistance(collision_model, collision_state, int(geom),
                                                             cube_proxy, .02, None)
                                      for geom in collision_hand_geoms])
                if previous is None:
                    initial_clearance = distances.min()
                    initial_height = wrist_height
                elif wrist_height < initial_height - .0001 or np.any(distances < np.minimum(previous, .001) - 1e-5):
                    return False
                if support_limit is not None:
                    hand_z = hand_minimum_z()
                    if initial_hand_z is None:
                        initial_hand_z = hand_z
                    elif hand_z < min(previous_hand_z, support_limit) - .0001:
                        return False
                    previous_hand_z = hand_z
                previous = distances
            if (initial_hand_z is not None and initial_hand_z < support_limit
                    and previous_hand_z >= initial_hand_z + .003 and initial_clearance >= .001):
                support_escape_updates += 1
                return True
            return wrist_height >= initial_height + .003 and distances.min() >= initial_clearance + .001
        if rank_closure:
            digit_names = ("right_hand_thumb", "right_hand_middle")
            digit_joints = [np.array([i for i, name in enumerate(names) if name.startswith(prefix)])
                            for prefix in digit_names]
            digit_addresses = [np.asarray(collision_addresses)[indices] for indices in digit_joints]
            digit_geoms = [
                [int(geom) for geom in collision_hand_geoms
                 if collision_model.body(int(collision_model.geom_bodyid[geom])).name.startswith(prefix)]
                for prefix in digit_names
            ]

            def closure_faces(encoders, cube_inverse):
                clearance_size = collision_model.geom_size[cube_proxy].copy()
                collision_model.geom_size[cube_proxy] = clearance_size - .003 + closure_proxy_margin
                try:
                    return preview_closure_faces(encoders, cube_inverse)
                finally:
                    collision_model.geom_size[cube_proxy] = clearance_size

            def preview_closure_faces(encoders, cube_inverse):
                faces = [None, None]
                nearest = np.zeros(6)
                box_center = collision_state.mocap_pos[cube_proxy_mocap]
                halfsize = collision_model.geom_size[cube_proxy]
                # Trace each digit from its encoder position to its closure command.
                samples = np.linspace(.05, closure_duration, 20) if opposed_closure else np.linspace(.10, 1., 10)
                for sample in samples:
                    for digit, (indices, qpos) in enumerate(zip(digit_joints, digit_addresses, strict=True)):
                        start = encoders[indices]
                        closure_fraction = sample
                        if opposed_closure:
                            start = initial[indices]
                            delay = thumb_delay if digit == 0 else 0.
                            closure_fraction = preclosure + (1. - preclosure) * np.clip(
                                (sample - delay) / closure_ramp, 0., 1.)
                        collision_state.qpos[qpos] = start + closure_fraction * (grip_target[indices] - start)
                    mujoco.mj_kinematics(collision_model, collision_state)
                    for digit, geoms in enumerate(digit_geoms):
                        if faces[digit] is not None:
                            continue
                        for geom in geoms:
                            distance = mujoco.mj_geomDistance(
                                collision_model, collision_state, geom, cube_proxy, .006, nearest)
                            if distance <= .002:
                                face_point = cube_inverse.apply(nearest[3:] - box_center) / halfsize
                                axis = int(np.argmax(abs(face_point)))
                                edge_margin = 1. - np.max(np.abs(np.delete(face_point, axis)))
                                faces[digit] = (axis, np.sign(face_point[axis]), edge_margin, sample, face_point[2])
                                break
                    if all(face is not None for face in faces):
                        break
                for indices, qpos in zip(digit_joints, digit_addresses, strict=True):
                    collision_state.qpos[qpos] = encoders[indices]
                return faces

            def opposing_contacts(faces):
                if None in faces:
                    return False
                axis, sign = faces[0][:2]
                axis_b, sign_b = faces[1][:2]
                return bool(axis != 2 and axis_b == axis and sign_b == -sign)
    grip_target = closed.copy()
    for finger, scale in (("middle", middle_curl), ("index", index_curl)):
        for segment in range(2):
            index = names.index(f"right_hand_{finger}_{segment}_joint")
            limit = calibration.jnt_range[calibrated_joints[index]]
            grip_target[index] = np.clip(closed[index] * scale, *limit)
    grip_joints = [names.index(f"right_hand_{name}_joint")
                   for name in ("thumb_1", "index_0" if index_pinch else "middle_0")]
    grip_limits = calibration.jnt_range[calibrated_joints[grip_joints]]
    preload_targets = np.clip(
        grip_target[grip_joints] + slip_preload * np.sign(grip_target[grip_joints] - initial[grip_joints]),
        *grip_limits.T)
    index_joints = [names.index(f"right_hand_index_{segment}_joint") for segment in range(2)]
    closure_duration = max(1., closure_ramp + thumb_delay + .05)
    latched_fingers = None
    pinch_resistance_steps = 0
    pinch_latch_time = None
    applied_pinch_preload = None
    try:
        if plan_task is not None:
            observation = camera.observe(data, "onboard_vision")
            task = plan_task(observation.rgb)
        if record_frame is not None:
            record_frame(model, data, camera, "start")
        phases = [("pregrasp", 1.5), ("above_object", 1.5), ("reach", 4.),
                  ("close", closure_duration), ("lift", max(2., lift_ramp + 1.2))]
        if inspect_held:
            phases.append(("inspect", 1.))
        if task == "pick_place":
            phases.extend((("place", max(place_seconds, 6.) if level_place else
                            place_seconds if visual_place else 2.), ("release", 3.5 if level_place else 1.)))
        for phase, seconds in phases:
            phase_steps = round(seconds / model.opt.timestep)
            extra_steps = round(descent_grace / model.opt.timestep) if phase == "place" else 0
            if phase == "reach" and (reverse_occluded_reach or sweep_support_clearance):
                extra_steps = round(1.5 / model.opt.timestep)
            for step in range(phase_steps + extra_steps):
                if step >= phase_steps:
                    extend_phase = (entered_descent if phase == "place" else
                                    reach_reversal_updates > 0 or support_escape_updates > 0)
                    if not extend_phase:
                        break
                encoders = camera.joint_positions(data)
                encoder_velocity = (encoders - previous_encoders) / model.opt.timestep
                previous_encoders = encoders
                filtered_arm_velocity += settle_alpha * (encoder_velocity[arm] - filtered_arm_velocity)
                observation_ticks = place_observation_ticks if phase == "place" else 10
                observe_floor = free_standing or (phase == "place" and level_placement_geometry)
                if observe_floor and step % observation_ticks == 0:
                    obs = camera.observe(data, "onboard_vision")
                    floor_details = {}
                    floor = estimate_floor(calibration, "head_rgbd", names, obs, floor_details)
                    if floor is None:
                        first_failure = f"{phase}:floor_unobserved"
                        floor_failure = {"time_s": float(obs.timestamp), **floor_details}
                        np.savez_compressed(output / "floor_failure_rgbd.npz", rgb=obs.rgb, depth=obs.depth,
                                            intrinsics=obs.intrinsics, joints=encoders)
                        break
                    up, base_height = floor
                    tilt_axis = np.cross(up, [0., 0., 1.])
                    tilt_sine = np.linalg.norm(tilt_axis)
                    standing_attitude = Rotation.from_rotvec(tilt_axis * (np.arctan2(tilt_sine, up[2])
                                                            / max(tilt_sine, 1e-8)))
                    floor_updates += 1
                if grip_gate and step % 10 == 0 and phase in {"lift", "inspect", "place"}:
                    held_target = grip_target if latched_fingers is None else latched_fingers
                    finger_targets = (preload_targets if phase == "place" and placement_preload_active
                                      else held_target[grip_joints])
                    grip_error = abs(finger_targets - encoders[grip_joints])
                    grip_gate_errors = grip_error.tolist()
                    grip_gate_samples += 1
                    grip_minimum = .15 if latched_fingers is None else .035
                    unloaded = grip_error < grip_minimum
                    # During placement, load can move between fingers while
                    # the object is still held. Release also needs visual confirmation.
                    grip_lost = np.all(unloaded) if phase == "place" else np.any(unloaded)
                    grip_loss_samples = grip_loss_samples + 1 if grip_lost else 0
                    if grip_loss_samples >= 3:
                        first_failure = f"{phase}:encoder_grip_lost"
                        break
                if step % observation_ticks == 0 and phase in {"pregrasp", "above_object", "reach", "lift", "inspect", "place"}:
                    reverse_arm_command = None
                    registered_rotation = None
                    placement_preload_active = False
                    index_recovery = 0.
                    confirm_release = False
                    accelerate_descent = False
                    held_center_in_wrist = None
                    alignment = Rotation.from_euler("z", commanded_alignment if slew_alignment else 0.)
                    wrist_goal_rotation = alignment * palm_down
                    if phase == "place" and align_placement_yaw:
                        wrist_goal_rotation = Rotation.from_euler("z", placement_yaw_command) * wrist_goal_rotation
                    if phase == "place" and transfer_yaw:
                        yaw_fraction = min(1., step * model.opt.timestep / .75)
                        wrist_goal_rotation = Rotation.from_euler("z", transfer_yaw * yaw_fraction) * wrist_goal_rotation
                    current_grasp_offset = alignment.apply(grasp_offset)
                    target_is_wrist_goal = False
                    target_rays = None
                    visible_surface = None
                    side_center = None
                    continuing_occluded = False
                    hold_descent_xy = False
                    up_in_base = (standing_attitude.inv().apply([0., 0., 1.])
                                  if phase == "place" and level_placement_geometry else np.array([0., 0., 1.]))
                    if phase == "place" and hold_transfer_height and transfer_wrist_height is None:
                        kinematics.qpos[addresses] = encoders
                        mujoco.mj_kinematics(calibration, kinematics)
                        transfer_wrist_height = float(kinematics.xpos[calibrated_wrist] @ up_in_base)
                    if phase == "inspect":
                        if inspection_goal is None:
                            kinematics.qpos[addresses] = encoders
                            mujoco.mj_kinematics(calibration, kinematics)
                            inspection_goal = kinematics.xpos[calibrated_wrist].copy() + [-.04, -.075, .025]
                        target = inspection_goal.copy()
                        target_is_wrist_goal = True
                    elif phase == "lift" and encoder_lift:
                        if lift_goal is None:
                            kinematics.qpos[addresses] = encoders
                            mujoco.mj_kinematics(calibration, kinematics)
                            lift_goal = kinematics.xpos[calibrated_wrist].copy()
                            lift_wrist_rotation = Rotation.from_matrix(kinematics.xmat[calibrated_wrist].reshape(3, 3))
                        if preserve_lift_wrist:
                            wrist_goal_rotation = lift_wrist_rotation
                        target = lift_goal.copy()
                        target_is_wrist_goal = True
                        lift_fraction = min(1., step * model.opt.timestep / lift_ramp) if lift_ramp else 1.
                        target[2] += encoder_lift_height * lift_fraction * lift_fraction * (3. - 2. * lift_fraction)
                    else:
                        target = None
                    if target is None:
                        if not observe_floor:
                            obs = camera.observe(data, "onboard_vision")
                        label = "target" if phase == "place" else "object"
                        object_mask = object_detector(obs) if object_detector is not None else None
                        if target_color:
                            origin, axes = camera_optical_in_base(calibration, "head_rgbd", names, obs)
                            object_mask = raised_target(obs, target_color, origin, axes)
                        poses = estimator.update(obs, object_mask=object_mask).poses
                        detection = poses.get(label)
                        if depth_trajectory and phase == "pregrasp" and step == 0 and detection is not None:
                            # Export a single live frame for the optional SAM 3D
                            # comparison. These artifacts are never loaded by control.
                            hue, saturation, value = np.moveaxis(
                                cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2HSV), -1, 0)
                            valid = np.isfinite(obs.depth) & (obs.depth > .05) & (obs.depth < 3.)
                            red = ((hue < 12) | (hue > 170)) & (saturation > 150) & (value > 60)
                            red = valid & (red if object_mask is None else object_mask)
                            _, components, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8))
                            mask = components == int(np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1)
                            y, x = np.indices(obs.depth.shape)
                            k = obs.intrinsics
                            z = np.where(valid, obs.depth, np.nan)
                            pointmap = np.stack(((k[0, 2] - x) * z / k[0, 0],
                                                 (k[1, 2] - y) * z / k[1, 1], z), axis=-1)
                            np.savez_compressed(output / "sam3d_input.npz", rgb=obs.rgb, mask=mask,
                                                pointmap=pointmap.astype(np.float32), intrinsics=k)
                        held = poses.get("object") if phase == "place" and visual_place else None
                        place_pair_missing = phase == "place" and visual_place and held is None
                        if occluded_finish and phase == "reach" and detection is None:
                            status = check_occluded_finish(calibration, "head_rgbd", names, obs, grasp_estimate)
                            occlusion_checks[status] += 1
                            continuing_occluded = status == "verified"
                            if not continuing_occluded:
                                grasp_estimate = None
                        if continuing_occluded:
                            target = grasp_estimate.wrist_goal.copy()
                            wrist_goal_rotation = Rotation.from_quat(grasp_estimate.wrist_quaternion)
                            target_is_wrist_goal = True
                        elif detection is None or place_pair_missing:
                            if active_view_retry and phase == "reach" and last_visible_reach_yaw is not None:
                                occluded_yaws.add(last_visible_reach_yaw)
                                last_visible_reach_yaw = None
                            aligned_place_frames = 0
                            if phase == "place":
                                footprint_history.append(False)
                            if (keep_target_visible and phase in approach_phases and visible_arm_commands
                                    and visibility_recovery_updates < 12):
                                # Replay recent joint commands in reverse while the hand is open.
                                # There is no retained target location or scene geometry.
                                if cartesian_wrist_reference:
                                    retreat_encoders = visible_arm_commands[0]
                                    reverse_arm_command = retreat_encoders[arm]
                                    kinematics.qpos[addresses] = retreat_encoders
                                    mujoco.mj_kinematics(calibration, kinematics)
                                    two_point.command(
                                        kinematics.xpos[calibrated_wrist],
                                        Rotation.from_matrix(kinematics.xmat[calibrated_wrist].reshape(3, 3)),
                                    )
                                else:
                                    reverse_arm_command = visible_arm_commands.pop()
                                kinematics.qpos[addresses] = encoders
                                mujoco.mj_kinematics(calibration, kinematics)
                                target = kinematics.xpos[calibrated_wrist].copy()
                                target_is_wrist_goal = True
                                settled_frames = 0
                                visibility_recovery_updates += 1
                                recovering_visibility = True
                            elif not (phase == "place" and reveal_marker and reveal_updates < 20):
                                missing = "object" if place_pair_missing and detection is not None else label
                                first_failure = f"{phase}:missing_{missing}"
                                break
                            else:
                                if reveal_goal is None:
                                    kinematics.qpos[addresses] = encoders
                                    mujoco.mj_kinematics(calibration, kinematics)
                                    reveal_goal = kinematics.xpos[calibrated_wrist].copy() + [0., -.10, .025]
                                target = reveal_goal.copy()
                                target_is_wrist_goal = True
                                reveal_updates += 1
                        else:
                            target = camera_target_in_base(calibration, "head_rgbd", names, obs, detection)
                            if occluded_finish and phase == "reach":
                                visible_surface = target.copy()
                            if keep_target_visible and phase in approach_phases:
                                visibility_reacquisitions += int(recovering_visibility)
                                recovering_visibility = False
                                ray_origin, optical_rotation = camera_optical_in_base(
                                    calibration, "head_rgbd", names, obs)
                                offsets = np.array([[0., 0., 0.], [-.008, 0., 0.], [.008, 0., 0.],
                                                    [0., -.008, 0.], [0., .008, 0.]])
                                vectors = target - ray_origin + offsets @ optical_rotation.T
                                lengths = np.linalg.norm(vectors, axis=1)
                                target_rays = vectors / lengths[:, None]
                                if side_grasp:
                                    fit = fit_round_rgbd(obs, ray_origin, optical_rotation,
                                                         target, detection.position[2], object_mask)
                                    if fit is None and target_color:
                                        plane = observed_support_height(obs, ray_origin, optical_rotation, target)
                                        if plane is not None:
                                            center = supported_center(obs, object_mask, ray_origin, optical_rotation, plane)
                                            if center is not None:
                                                fit = (center, None)
                                                side_fit_checks["supported_center"] += 1
                                    side_fit_checks["accepted" if fit is not None else "rejected"] += 1
                                    if fit is None:
                                        first_failure = f"{phase}:side_surface_unverified"
                                        break
                                    side_center, _ = fit
                            if held is not None:
                                held_surface = camera_target_in_base(calibration, "head_rgbd", names, obs, held)
                                if level_place:
                                    origin, axes = camera_optical_in_base(calibration, "head_rgbd", names, obs)
                                    fit = fit_round_rgbd(obs, origin, axes, held_surface, held.position[2], object_mask)
                                    if fit is None:
                                        first_failure = "place:held_surface_unverified"
                                        break
                                    held_surface, held_radius = fit
                                    target = locate_flat_marker(obs, origin, axes, held_surface, object_mask)
                                    if target is None:
                                        np.savez_compressed(output / "placement_failure_rgbd.npz",
                                                            rgb=obs.rgb, depth=obs.depth, intrinsics=obs.intrinsics,
                                                            origin=origin, axes=axes, held_surface=held_surface)
                                        first_failure = "place:marker_surface_unverified"
                                        break
                                    if lift_wrist_rotation is not None:
                                        wrist_goal_rotation = lift_wrist_rotation
                                seed_is_center = False
                                marker_shape = None
                                observed_pinch_gaps = None
                                observed_mesh_gaps = None
                                if fit_marker:
                                    origin, rotation = camera_optical_in_base(calibration, "head_rgbd", names, obs)
                                    if fit_marker_in_floor_frame:
                                        origin = standing_attitude.apply(origin)
                                        rotation = standing_attitude.as_matrix() @ rotation
                                    detected_center = None
                                    if dominant_marker_plane:
                                        detected_center = standing_attitude.apply(target) if fit_marker_in_floor_frame else target
                                    marker_shape = observed_marker_center(
                                        obs, origin, rotation, require_square=require_square_marker,
                                        detected_center=detected_center)
                                    if marker_shape is not None and fit_marker_in_floor_frame:
                                        center, halfsize, yaw = marker_shape
                                        marker_shape = (standing_attitude.inv().apply(center), halfsize, yaw)
                                    if marker_shape is not None:
                                        target = marker_shape[0]
                                        marker_fit_updates += 1
                                if fit_held:
                                    origin, rotation = camera_optical_in_base(calibration, "head_rgbd", names, obs)
                                    fit = observed_cube_center(obs, origin, rotation, None)
                                    if fit is not None:
                                        held_surface = fit[0]
                                        seed_is_center = True
                                        held_fit_updates += 1
                                if pinch_place:
                                    kinematics.qpos[addresses] = encoders
                                    mujoco.mj_kinematics(calibration, kinematics)
                                    pinch_center = kinematics.geom_xpos[grip_geoms].mean(axis=0)
                                    if np.linalg.norm(pinch_center - held_surface) < .085:
                                        held_surface = .75 * pinch_center + .25 * held_surface
                                        seed_is_center = True
                                        pinch_updates += 1
                                if fit_held_face:
                                    origin, rotation = camera_optical_in_base(calibration, "head_rgbd", names, obs)
                                    kinematics.qpos[addresses] = encoders
                                    mujoco.mj_kinematics(calibration, kinematics)
                                    face_center = held_center_from_face(
                                        obs, origin, rotation, kinematics.geom_xpos[grip_geoms])
                                    if face_center is not None:
                                        held_surface = face_center
                                        seed_is_center = True
                                        held_face_updates += 1
                                if register_held:
                                    observed_robot, origin, rotation = camera_kinematic_state(
                                        calibration, "head_rgbd", names, obs)
                                    registered = register_cube(obs, origin, rotation, held_surface, register_tilt,
                                                               seed_is_center=seed_is_center,
                                                               center_prior_weight=held_center_prior_weight)
                                    if registered is not None:
                                        held_surface, registered_rotation = registered
                                        registration_updates += 1
                                        grip_centers = observed_robot.geom_xpos[grip_geoms]
                                        cube_local = registered_rotation.inv().apply(grip_centers - held_surface)
                                        observed_pinch_gaps = np.linalg.norm(
                                            np.maximum(abs(cube_local) - .04, 0.), axis=1).tolist()
                                        collision_state.qpos[collision_addresses] = obs.proprioception["joint_position"]
                                        collision_model.geom_size[cube_proxy] = .04
                                        collision_state.mocap_pos[cube_proxy_mocap] = held_surface
                                        collision_state.mocap_quat[cube_proxy_mocap] = registered_rotation.as_quat(scalar_first=True)
                                        mujoco.mj_kinematics(collision_model, collision_state)
                                        observed_mesh_gaps = [
                                            float(mujoco.mj_geomDistance(collision_model, collision_state,
                                                                         geom, cube_proxy, .10, None))
                                            for geom in collision_grip_geoms
                                        ]
                                        if (recover_index_support and min(observed_mesh_gaps) <= .006
                                                and max(observed_mesh_gaps) <= .020):
                                            # Respond to unequal gaps while the cube is still near the pinch.
                                            imbalance = max(observed_mesh_gaps) - min(observed_mesh_gaps)
                                            index_recovery = float(np.interp(imbalance, [.002, .007, .020], [0., .5, 0.]))
                                            index_recovery_updates += int(index_recovery > 0.)
                                        if slip_preload:
                                            thumb, middle = grip_centers
                                            pinch_axis = middle - thumb
                                            pinch_axis /= max(float(np.linalg.norm(pinch_axis)), 1e-8)
                                            center_offset = held_surface - (thumb + middle) / 2
                                            off_axis_distance = float(np.linalg.norm(
                                                center_offset - (center_offset @ pinch_axis) * pinch_axis))
                                            placement_preload_active = off_axis_distance > .015
                                            placement_preload_updates += int(placement_preload_active)
                                # Scoring only. None of these errors can select a motion command.
                                measured_wrist = Rotation.from_matrix(data.xmat[wrist].reshape(3, 3))
                                cube_in_wrist = measured_wrist.inv().apply(data.xpos[cube] - data.xpos[wrist])
                                if initial_cube_in_wrist is None:
                                    initial_cube_in_wrist = cube_in_wrist
                                slip = float(np.linalg.norm(cube_in_wrist - initial_cube_in_wrist))
                                peak_cube_slip = max(peak_cube_slip, slip)
                                base_rotation = data.xmat[pelvis].reshape(3, 3)
                                marker_surface = (data.geom_xpos[marker_visual]
                                                  + data.geom_xmat[marker_visual].reshape(3, 3)[:, 2]
                                                  * model.geom_size[marker_visual, 2])
                                cube_in_base = base_rotation.T @ (data.xpos[cube] - data.xpos[pelvis])
                                surface_in_base = base_rotation.T @ (marker_surface - data.xpos[pelvis])
                                placement_estimate_trace.append({
                                    "time_s": float(obs.timestamp),
                                    "observed_fingertip_center_gaps_m": observed_pinch_gaps,
                                    "observed_fingertip_mesh_gaps_m": observed_mesh_gaps,
                                    "cube_error_xyz_m": (held_surface - (data.xpos[cube] - data.qpos[:3])).tolist(),
                                    "marker_error_xyz_m": (target - (data.xpos[marker] - data.qpos[:3])).tolist(),
                                    "cube_error_base_m": (held_surface - cube_in_base).tolist(),
                                    "marker_surface_error_base_m": (target - surface_in_base).tolist(),
                                    "cube_euler_deg": Rotation.from_matrix(data.xmat[cube].reshape(3, 3))
                                    .as_euler("xyz", degrees=True).tolist(),
                                    "cube_slip_in_wrist_m": slip,
                                    "evaluation_cube_in_wrist_m": cube_in_wrist.tolist(),
                                    "evaluation_cube_relative_to_marker_m": (
                                        data.xpos[cube] - data.xpos[marker]).tolist(),
                                    "evaluation_fixed_grasp_relative_to_marker_m": (
                                        data.xpos[wrist] + measured_wrist.apply(initial_cube_in_wrist)
                                        - data.xpos[marker]).tolist(),
                                    "evaluation_cube_bottom_above_marker_m": float(
                                        data.xpos[cube, 2] - .04 * abs(data.xmat[cube].reshape(3, 3)[2]).sum()
                                        - data.xpos[marker, 2]),
                                })
                                delta = target - held_surface
                                geometry_delta = delta.copy()
                                geometry_rotation = registered_rotation
                                if level_placement_geometry:
                                    geometry_delta = standing_attitude.apply(delta)
                                    delta = geometry_delta.copy()
                                    if registered_rotation is not None:
                                        geometry_rotation = standing_attitude * registered_rotation
                                placement_estimate_trace[-1]["observed_marker_offset_m"] = delta.tolist()
                                xy_ready = np.linalg.norm(delta[:2]) <= .015
                                if level_place:
                                    lateral_error = np.linalg.norm(delta[:2])
                                    xy_ready = lateral_error <= .024
                                footprint_margin = None
                                footprint_axis_scale = None
                                footprint_tilt = None
                                if footprint_release:
                                    xy_ready = False
                                    if marker_shape is not None and registered_rotation is not None:
                                        _, marker_halfsize, marker_yaw = marker_shape
                                        if level_placement_geometry and not fit_marker_in_floor_frame:
                                            marker_axis = standing_attitude.apply(
                                                [np.cos(marker_yaw), np.sin(marker_yaw), 0.])
                                            marker_yaw = float(np.arctan2(marker_axis[1], marker_axis[0]))
                                        corners = geometry_rotation.apply(cube_corners) - geometry_delta
                                        in_marker = Rotation.from_euler("z", -marker_yaw)
                                        marker_points = in_marker.apply(corners)
                                        footprint_margin = float(np.min(marker_halfsize - abs(marker_points[:, :2])))
                                        if prioritize_footprint_axis:
                                            axis_margin = np.min(marker_halfsize - abs(marker_points[:, :2]), axis=0)
                                            footprint_axis_scale = np.ones(2)
                                            footprint_axis_scale[int(np.argmin(axis_margin))] = 1.6
                                        xy_ready = footprint_margin >= .004
                                        footprint_fit_updates += int(xy_ready)
                                        if (tilt_for_footprint and not place_descent
                                                and np.linalg.norm(geometry_delta[:2]) <= .035):
                                            cube_points = geometry_rotation.apply(cube_corners)
                                            best_margin = footprint_margin
                                            for axis in ([1., 0., 0.], [-1., 0., 0.],
                                                         [0., 1., 0.], [0., -1., 0.]):
                                                tilt = tilt_for_footprint * np.asarray(axis)
                                                corners = Rotation.from_rotvec(tilt).apply(cube_points) - geometry_delta
                                                points_in_marker = in_marker.apply(corners)
                                                margin = float(np.min(marker_halfsize - abs(points_in_marker[:, :2])))
                                                if margin > best_margin:
                                                    footprint_tilt, best_margin = tilt, margin
                                        near_for_yaw = not yaw_near_marker or np.linalg.norm(delta[:2]) <= .030
                                        if align_placement_yaw and not place_descent and near_for_yaw:
                                            if footprint_yaw:
                                                centered = geometry_rotation.apply(cube_corners)
                                                yaw_center_offset = (
                                                    np.zeros(3) if centered_footprint_yaw else geometry_delta)
                                                margins = []
                                                for angle, rotation in zip(yaw_samples, yaw_rotations, strict=True):
                                                    rotated = in_marker.apply(rotation.apply(centered) - yaw_center_offset)
                                                    margin = np.min(marker_halfsize - abs(rotated[:, :2]))
                                                    margins.append(margin - .006 * abs(angle))
                                                yaw_error = yaw_samples[int(np.argmax(margins))]
                                            else:
                                                axes = geometry_rotation.as_matrix()
                                                planar_axis = axes[:, int(np.argmin(abs(axes[2])))]
                                                observed_yaw = np.arctan2(planar_axis[1], planar_axis[0])
                                                yaw_error = (marker_yaw - observed_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
                                            placement_yaw_command = float(np.clip(
                                                placement_yaw_command + place_update_fraction * np.clip(
                                                    .35 * yaw_error, -.025, .025),
                                                -placement_yaw_limit, placement_yaw_limit))
                                            placement_yaw_updates += 1
                                    footprint_history.append(xy_ready)
                                    placement_estimate_trace[-1].update(
                                        footprint_margin_m=footprint_margin,
                                        marker_halfsize_m=None if marker_shape is None else marker_shape[1].tolist(),
                                        placement_yaw_command_rad=placement_yaw_command,
                                        cube_registered=registered_rotation is not None)
                                if staged_place:
                                    horizontal_frames = horizontal_frames + 1 if xy_ready else 0
                                    recently_aligned = (footprint_window and xy_ready
                                                        and sum(footprint_history) >= descent_votes)
                                    if horizontal_frames >= place_confirm_frames or recently_aligned:
                                        place_descent = True
                                        entered_descent = True
                                if (retry_alignment and place_descent
                                        and (not retreat_descent or footprint_margin is not None)
                                        and np.linalg.norm(delta[:2]) > .035):
                                    place_descent = False
                                    placement_retries += 1
                                    horizontal_frames = 0
                                hold_descent_xy = steady_footprint and place_descent and xy_ready
                                lower_offset = .05
                                low_corner = False
                                slow_descent = False
                                if corner_descent and place_descent and registered_rotation is not None:
                                    half_height = .04 * np.sum(abs(geometry_rotation.as_matrix()[2]))
                                    bottom_gap = -geometry_delta[2] - half_height
                                    lower_offset = half_height + .012
                                    low_corner = bottom_gap < .035
                                    slow_descent = bottom_gap < slow_descent_gap
                                    low_corner_updates += int(low_corner)
                                    placement_estimate_trace[-1]["estimated_bottom_gap_m"] = float(bottom_gap)
                                    accelerate_descent = scale_descent_speed and xy_ready and not slow_descent
                                hover_offset = .115
                                if placement_hover_gap and registered_rotation is not None:
                                    half_height = .04 * np.sum(abs(geometry_rotation.as_matrix()[2]))
                                    observed_gap = -geometry_delta[2] - half_height
                                    hover_gap = np.clip(observed_gap, placement_hover_gap - hover_raise_deadband,
                                                        placement_hover_gap)
                                    hover_offset = half_height + hover_gap
                                delta[2] += lower_offset if place_descent or not staged_place else hover_offset
                                if level_place:
                                    # Move over the target before descending. Moving
                                    # diagonally down can pull a held object across the desk.
                                    hover = .010 + .075 * np.clip((lateral_error - .024) / .027, 0., 1.)
                                    delta[2] = target[2] + held_radius + hover - held_surface[2]
                                last_place_delta = delta.tolist()
                                aligned = ((place_descent or not staged_place)
                                           and xy_ready and abs(delta[2]) <= .025)
                                if level_place:
                                    clearance = held_surface[2] - held_radius - target[2]
                                    aligned = xy_ready and -.007 <= clearance <= .016
                                if corner_descent:
                                    aligned = (aligned and registered_rotation is not None
                                               and 0. <= bottom_gap <= .025)
                                # Require both calibrated fingertips near the currently fitted cube.
                                grip_near_cube = (observed_mesh_gaps is not None
                                                  and max(observed_mesh_gaps) <= .010)
                                if footprint_release:
                                    aligned = aligned and grip_near_cube
                                aligned_place_frames = aligned_place_frames + 1 if aligned else 0
                                placement_estimate_trace[-1].update(
                                    release_footprint_ready=bool(xy_ready),
                                    release_grip_near_cube=grip_near_cube,
                                    release_aligned=bool(aligned),
                                    release_confirmation_frames=aligned_place_frames,
                                )
                                confirm_release = hold_release_confirmation and aligned
                                place_servo_updates += 1
                                kinematics.qpos[addresses] = encoders
                                mujoco.mj_kinematics(calibration, kinematics)
                                if preserve_descent_wrist:
                                    if place_descent:
                                        if descent_wrist_rotation is None:
                                            descent_wrist_rotation = Rotation.from_matrix(
                                                kinematics.xmat[calibrated_wrist].reshape(3, 3))
                                        wrist_goal_rotation = descent_wrist_rotation
                                    else:
                                        descent_wrist_rotation = None
                                if footprint_tilt is not None:
                                    if level_placement_geometry:
                                        footprint_tilt = standing_attitude.inv().apply(footprint_tilt)
                                    measured = Rotation.from_matrix(kinematics.xmat[calibrated_wrist].reshape(3, 3))
                                    wrist_goal_rotation = Rotation.from_rotvec(footprint_tilt) * measured
                                    footprint_tilt_updates += 1
                                if (level_held and (place_descent or level_before_descent) and marker_shape is not None
                                        and registered_rotation is not None):
                                    # Level the most upright cube face using the
                                    # current frame and encoder wrist orientation.
                                    axes = geometry_rotation.as_matrix()
                                    normal = axes[:, np.argmax(abs(axes[2]))]
                                    normal = normal * np.sign(normal[2])
                                    tilt_axis = np.cross(normal, [0., 0., 1.])
                                    tilt_sine = np.linalg.norm(tilt_axis)
                                    if tilt_sine > 1e-6:
                                        tilt_step = min(.065, np.arctan2(tilt_sine, normal[2]))
                                        measured = Rotation.from_matrix(kinematics.xmat[calibrated_wrist].reshape(3, 3))
                                        tilt_update = tilt_step * tilt_axis / tilt_sine
                                        if level_placement_geometry:
                                            tilt_update = standing_attitude.inv().apply(tilt_update)
                                        leveled = Rotation.from_rotvec(tilt_update) * measured
                                        adjustment = (leveled * wrist_goal_rotation.inv()).as_rotvec()
                                        adjustment[2] = 0.
                                        adjustment *= min(1., .50 / max(np.linalg.norm(adjustment), 1e-6))
                                        wrist_goal_rotation = Rotation.from_rotvec(adjustment) * wrist_goal_rotation
                                if footprint_axis_scale is not None and not xy_ready:
                                    marker_delta = in_marker.apply(delta)
                                    marker_delta[:2] *= footprint_axis_scale
                                    delta = in_marker.inv().apply(marker_delta)
                                correction = np.clip(place_gain * delta, -.025, .025)
                                if level_place:
                                    # The wrist command is separately slew limited by mode 1.
                                    # Provide enough horizontal lead to overcome tracking residual.
                                    correction[:2] = np.clip(2.5 * delta[:2], -.080, .080)
                                    correction[2] = np.clip(delta[2], -.015, .020)
                                    desired_wrist_x = kinematics.xpos[calibrated_wrist, 0] + delta[0]
                                    lean_goal = np.clip(2.8 * (desired_wrist_x - .39), 0., .28)
                                    lean_step = .006 if gentle_transfer else .012
                                    place_waist_pitch += np.clip(lean_goal - place_waist_pitch, -lean_step, lean_step)
                                if staged_place:
                                    staged_delta = .60 * place_gain * delta
                                    downward_limit = .010
                                    if place_descent and xy_ready:
                                        staged_delta[2] *= descent_gain
                                        downward_limit *= descent_gain
                                    correction = np.clip(staged_delta,
                                                         [-.016, -.016, -downward_limit], [.016, .016, .010])
                                if corner_descent and place_descent:
                                    if registered_rotation is None:
                                        # Without a current footprint there is
                                        # no basis for lowering the cube.
                                        correction[2] = max(0., correction[2])
                                    else:
                                        if low_corner:
                                            correction[:2] = 0.
                                        if slow_descent:
                                            correction[2] = max(-near_surface_step, correction[2])
                                if guard_descent and place_descent and not xy_ready:
                                    # Cancel pending downward motion as well as
                                    # the new correction when the descent is blocked.
                                    correction[2] = max(0., correction[2])
                                    if commanded_place_wrist is not None:
                                        pending_height = (commanded_place_wrist - kinematics.xpos[calibrated_wrist]) @ up_in_base
                                        commanded_place_wrist -= min(0., pending_height) * up_in_base
                                    placement_estimate_trace[-1]["guarded_descent"] = True
                                    if retreat_descent and (footprint_margin is None or low_corner):
                                        # Lift away from the surface before
                                        # steering with another footprint fit.
                                        hold_descent_xy = True
                                        correction[:2] = 0.
                                        correction[2] = np.clip(
                                            transfer_wrist_height - kinematics.xpos[calibrated_wrist] @ up_in_base, 0., .025)
                                        placement_estimate_trace[-1]["retreating_descent"] = True
                                if raise_for_marker_fit and marker_shape is None:
                                    # The current detection gives a bearing, but a
                                    # partial outline cannot authorize descent.
                                    place_descent = False
                                    hold_descent_xy = True
                                    correction[:2] = 0.
                                    correction[2] = np.clip(.17 + geometry_delta[2], 0., .012)
                                    marker_fit_recovery_updates += int(correction[2] > 0.)
                                if level_placement_geometry:
                                    correction = standing_attitude.inv().apply(correction)
                                target = kinematics.xpos[calibrated_wrist].copy() + correction
                                if center_rotation_compensation and place_descent and xy_ready and grip_near_cube:
                                    measured_wrist = Rotation.from_matrix(kinematics.xmat[calibrated_wrist].reshape(3, 3))
                                    cube_offset = held_surface - kinematics.xpos[calibrated_wrist]
                                    held_center_in_wrist = measured_wrist.inv().apply(cube_offset)
                                target_is_wrist_goal = True
                    minimum_height = None
                    reach_support_height = None
                    cube_fit = None
                    if reverse_arm_command is None and not continuing_occluded and (
                            tabletop_clearance and (phase in {"pregrasp", "reach"}
                                                    or keep_target_visible and phase == "above_object") or
                            fit_top and phase in approach_phases):
                        origin, rotation = camera_optical_in_base(calibration, "head_rgbd", names, obs)
                        raw_surface = target.copy()
                        support = observed_support_height(obs, origin, rotation, target, ignore_marker=isolate_support)
                        if support is None:
                            first_failure = f"{phase}:unobserved_support"
                            break
                        if tabletop_clearance and (phase == "reach" or target_rays is not None):
                            minimum_height = support - lowest_tip + .015
                            reach_support_height = support
                        if fit_top:
                            center = observed_cube_center(obs, origin, rotation, support)
                            if center is None:
                                if not partial_face:
                                    first_failure = f"{phase}:cube_top_unobserved"
                                    break
                                # Move slightly inside the visible surface along
                                # the current camera ray. There is no cached pose.
                                ray = target - origin
                                target += .018 * ray / np.linalg.norm(ray)
                                target[2] = max(target[2], support + .015)
                                partial_face_updates += 1
                            else:
                                target, edge_yaw, halfsize = center
                                cube_fit = (target.copy(), edge_yaw, halfsize)
                                top_fit_updates += 1
                                if align_faces:
                                    # The four equivalent cuboid axes allow the
                                    # smallest motion from the nominal wrist yaw.
                                    correction = (edge_yaw - closing_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
                                    if slew_alignment:
                                        commanded_alignment += np.clip(correction - commanded_alignment, -.06, .06)
                                        correction = commanded_alignment
                                    rotation = Rotation.from_euler("z", correction)
                                    wrist_goal_rotation = rotation * palm_down
                                    current_grasp_offset = rotation.apply(grasp_offset)
                                    face_alignment_updates += 1
                        if register_approach and phase in {"pregrasp", "above_object", "reach"}:
                            # Registration requires the camera rotation, not
                            # the optional adjustment to the hand orientation.
                            origin, camera_rotation = camera_optical_in_base(calibration, "head_rgbd", names, obs)
                            registered = register_cube(obs, origin, camera_rotation, raw_surface)
                            if registered is not None:
                                registered_center, approach_rotation = registered
                                if .025 < registered_center[2] - support < .075:
                                    target = registered_center
                                    approach_registration_updates += 1
                                    if phase == "reach" and (
                                            registered_sweep or (registered_sweep_fallback and cube_fit is None)):
                                        axis = approach_rotation.as_matrix()[:, 0]
                                        cube_fit = (registered_center.copy(), np.arctan2(axis[1], axis[0]),
                                                    np.full(3, .04))
                                        registered_sweep_updates += 1
                    if side_center is not None:
                        turn = Rotation.from_euler("z", side_grasp * .72)
                        wrist_goal_rotation = turn * wrist_goal_rotation
                        current_grasp_offset = turn.apply(current_grasp_offset)
                        target = side_center
                    if not target_is_wrist_goal:
                        target += current_grasp_offset
                    if phase in approach_phases and not continuing_occluded:
                        target[1] += grasp_shift_y
                    if minimum_height is not None:
                        target[2] = max(target[2], minimum_height)
                    if (phase == "place" and hold_transfer_height and not place_descent
                            and not (placement_hover_gap and registered_rotation is not None)):
                        target += max(0., transfer_wrist_height - target @ up_in_base) * up_in_base
                    if phase == "place" and smooth_place and not confirm_release:
                        if commanded_place_wrist is None:
                            kinematics.qpos[addresses] = encoders
                            mujoco.mj_kinematics(calibration, kinematics)
                            commanded_place_wrist = kinematics.xpos[calibrated_wrist].copy()
                        if anchor_descent_xy:
                            if hold_descent_xy and descent_anchor_xy is None:
                                descent_anchor_xy = kinematics.xpos[calibrated_wrist, :2].copy()
                            elif not hold_descent_xy:
                                descent_anchor_xy = None
                            if descent_anchor_xy is not None:
                                commanded_place_wrist[:2] = descent_anchor_xy
                        remaining = target - commanded_place_wrist
                        change = place_smoothing_gain * remaining
                        if direct_aligned_descent and accelerate_descent:
                            change += ((remaining - change) @ up_in_base) * up_in_base
                        if hold_descent_xy:
                            change = (change @ up_in_base) * up_in_base
                        speed_limit = place_update_fraction * (.004 if place_descent else .009)
                        limited_change = change.copy()
                        vertical_change = change @ up_in_base
                        if accelerate_descent and vertical_change < 0.:
                            limited_change += (vertical_change / descent_gain - vertical_change) * up_in_base
                        norm = np.linalg.norm(limited_change)
                        if norm > speed_limit:
                            change *= speed_limit / norm
                        commanded_place_wrist += change
                        target = commanded_place_wrist.copy()
                    if screen_descent and phase == "reach" and reverse_arm_command is None:
                        if cube_fit is None:
                            if not (reverse_occluded_reach and screened_arm_commands and reach_reversal_updates < 8):
                                first_failure = "reach:insufficient_cube_geometry_for_screen"
                                break
                            reverse_arm_command = screened_arm_commands.pop()
                            reach_reversal_updates += 1
                        else:
                            candidate = clear_open_descent(open_hand_vertices, wrist_goal_rotation, target, *cube_fit)
                            if candidate is None:
                                if not (screen_grasp_endpoint and route_grasp):
                                    first_failure = "reach:no_clear_open_descent"
                                    break
                            else:
                                target = candidate
                            screened_updates += 1
                    if phase == "pregrasp" and not target_is_wrist_goal:
                        target += [-.27 + wrist_standoff_m, -.10, .11 + approach_lift]
                    elif phase == "above_object" and not target_is_wrist_goal:
                        target += ([0., side_grasp * .085, .06] if side_center is not None
                                   else [0., -.10, .11 + approach_lift])
                    elif phase == "lift" and not encoder_lift:
                        target[2] += .11
                    kinematics.qpos[addresses] = encoders
                    lower, upper = calibration.jnt_range[calibrated_joints[arm]].T
                    jacobian = np.zeros((3, calibration.nv))
                    angular = np.zeros_like(jacobian)
                    mujoco.mj_kinematics(calibration, kinematics)
                    measured_wrist_position = kinematics.xpos[calibrated_wrist].copy()
                    measured_wrist_rotation = Rotation.from_matrix(
                        kinematics.xmat[calibrated_wrist].reshape(3, 3))
                    screen_depth_path = depth_trajectory and phase == "reach" and target_rays is not None
                    depth_conflicts = []
                    if screen_depth_path:
                        # Snapshot the current sensor pose for screening the whole
                        # proposed joint interpolation before sending its first step.
                        path_start = encoders[arm]
                        path_axes = optical_rotation
                        path_origin = ray_origin
                    yaw_options = (0., -.20, .20, -.38, .38) if choose_wrist and phase == "reach" else (0.,)
                    screen_endpoint = screen_grasp_endpoint and phase == "reach" and reverse_arm_command is None
                    if mesh_descent and phase == "reach" and reverse_arm_command is None:
                        cube_center, cube_yaw, halfsize = cube_fit
                        collision_state.qpos[collision_addresses] = encoders
                        collision_state.mocap_pos[cube_proxy_mocap] = cube_center
                        collision_state.mocap_quat[cube_proxy_mocap] = Rotation.from_euler(
                            "z", cube_yaw).as_quat(scalar_first=True)
                        collision_model.geom_size[cube_proxy] = halfsize + .003
                        if reach_visibility_score:
                            top_offsets = np.array([[0., 0.], [.55, 0.], [-.55, 0.],
                                                    [0., .55], [0., -.55]])
                            top_samples = np.column_stack((top_offsets * halfsize[:2], np.full(5, halfsize[2])))
                            cube_rays = Rotation.from_euler("z", cube_yaw).apply(top_samples) + cube_center - origin
                            ray_lengths = np.linalg.norm(cube_rays, axis=1)
                            cube_rays /= ray_lengths[:, None]
                    if screen_endpoint:
                        yaw_options += (-.55, .55)
                    grasp_offsets = (np.zeros(3),)
                    if side_center is not None:
                        yaw_options = (0., -.15, .15)
                        if depth_detour and screen_depth_path:
                            grasp_offsets += tuple(np.array(offset) for offset in (
                                [-.045, side_grasp * .020, .018],
                                [-.040, -side_grasp * .035, .015],
                                [-.030, 0., .045],
                            ))
                    elif target_rays is not None and phase == "above_object":
                        grasp_offsets += tuple(np.array(offset) for offset in (
                            [0., -.10, -.06], [-.10, 0., -.06], [-.10, -.05, 0.],
                            [0., .10, -.06], [0., .20, -.06], [-.10, .15, 0.],
                        ))
                    elif target_rays is not None and phase == "reach":
                        yaw_options = (0., -.25, .25, -.45, .45)
                    if screen_endpoint and rank_closure:
                        # A square fit may report equivalent axes 90° apart.
                        # Canonicalize them before identifying a candidate by index.
                        offset_yaw = (cube_yaw + np.pi / 4.) % (np.pi / 2.) - np.pi / 4.
                        face_frame = Rotation.from_euler("z", offset_yaw)
                        grasp_offsets += tuple(face_frame.apply(offset) for offset in
                                               ([.012, 0., 0.], [-.012, 0., 0.], [0., .012, 0.], [0., -.012, 0.]))
                        if lower_grasp_candidates:
                            grasp_offsets += tuple(offset + [0., 0., -.012] for offset in grasp_offsets)
                    best = None
                    best_order = None
                    previous_choice_status = None
                    orientation_weight = (descent_orientation_weight
                                          if phase == "place" and place_descent else .04)
                    # If a reach hid the object, fall back to the baseline
                    # ranking when fresh geometry becomes available again.
                    contact_height_weight = match_contact_height if reach_reversal_updates == 0 else 0.
                    for yaw_offset in yaw_options:
                        for offset_index, grasp_adjustment in enumerate(grasp_offsets):
                            using_depth_detour = depth_detour and screen_depth_path and side_center is not None and offset_index > 0
                            grasp_choice = (yaw_offset, offset_index)
                            yaw_rotation = Rotation.from_euler("z", yaw_offset)
                            candidate_rotation = yaw_rotation * wrist_goal_rotation
                            candidate_target = target + yaw_rotation.apply(current_grasp_offset) - current_grasp_offset + grasp_adjustment
                            if using_depth_detour:
                                if yaw_offset != 0.:
                                    continue
                                candidate_target = measured_wrist_position + grasp_adjustment
                                candidate_rotation = measured_wrist_rotation
                            if held_center_in_wrist is not None:
                                candidate_target += cube_offset
                            if minimum_height is not None:
                                candidate_target[2] = max(candidate_target[2], minimum_height)
                            kinematics.qpos[addresses] = encoders
                            for _ in range(16):
                                mujoco.mj_kinematics(calibration, kinematics)
                                mujoco.mj_comPos(calibration, kinematics)
                                wrist_rotation = Rotation.from_matrix(kinematics.xmat[calibrated_wrist].reshape(3, 3))
                                wrist_position = kinematics.xpos[calibrated_wrist]
                                if held_center_in_wrist is None:
                                    tracked_position = wrist_position
                                    mujoco.mj_jacBody(calibration, kinematics, jacobian, angular, calibrated_wrist)
                                else:
                                    # Use the currently observed cube center as a point on the wrist.
                                    tracked_position = wrist_position + wrist_rotation.apply(held_center_in_wrist)
                                    mujoco.mj_jac(calibration, kinematics, jacobian, angular,
                                                  tracked_position, calibrated_wrist)
                                rotation_error = (candidate_rotation * wrist_rotation.inv()).as_rotvec()
                                task_jacobian = np.vstack((jacobian, orientation_weight * angular))[:, velocity_indices]
                                task_error = np.r_[candidate_target - tracked_position,
                                                   orientation_weight * rotation_error]
                                delta = task_jacobian.T @ np.linalg.solve(
                                    task_jacobian @ task_jacobian.T + .004 * np.eye(6), task_error)
                                kinematics.qpos[addresses[arm]] = np.clip(
                                    kinematics.qpos[addresses[arm]] + np.clip(delta, -.12, .12), lower, upper)
                            mujoco.mj_kinematics(calibration, kinematics)
                            solution = kinematics.qpos[addresses[arm]].copy()
                            achieved = kinematics.xpos[calibrated_wrist]
                            if held_center_in_wrist is not None:
                                achieved = achieved + kinematics.xmat[calibrated_wrist].reshape(3, 3) @ held_center_in_wrist
                            error = float(np.linalg.norm(candidate_target - achieved))
                            path_fraction = 1.
                            if screen_depth_path:
                                for path_fraction in ((1., .65, .40, .25) if depth_prefix else (1.,)):
                                    centers = []
                                    for fraction in np.linspace(.2 * path_fraction, path_fraction, 5):
                                        kinematics.qpos[addresses[arm]] = path_start + fraction * (solution - path_start)
                                        mujoco.mj_kinematics(calibration, kinematics)
                                        centers.append(kinematics.xpos[calibrated_wrist].copy())
                                    if path_fraction < 1. and np.linalg.norm(centers[-1] - measured_wrist_position) < .015:
                                        depth_path = "prefix_too_short"
                                    else:
                                        depth_path = wrist_path_depth_status(
                                            obs, path_origin, path_axes, measured_wrist_position, centers,
                                            conflicts=depth_conflicts,
                                        )
                                    depth_trajectory_checks[depth_path if path_fraction == 1. else f"prefix:{depth_path}"] += 1
                                    if depth_path == "clear":
                                        break
                                if depth_path != "clear":
                                    continue
                                solution = path_start + path_fraction * (solution - path_start)
                            if screen_endpoint:
                                if error > .020 or not mesh_pose_clear(solution):
                                    if grasp_choice == previous_grasp_choice:
                                        previous_choice_status = "ik_residual" if error > .020 else "mesh_clearance"
                                    rejected_grasp_endpoints += 1
                                    continue
                            margin = np.minimum(solution - lower, upper - solution)
                            score = (error + .15 * np.maximum(.04 - margin, 0.).sum()
                                     + .01 * abs(yaw_offset) + .008 * np.linalg.norm(solution - goals[arm]))
                            if phase == "reach" and yaw_offset in occluded_yaws:
                                score += .18
                            predicted_opposed = False
                            blocked_rays = 0
                            if screen_endpoint and rank_closure:
                                faces = closure_faces(encoders, Rotation.from_euler("z", -cube_yaw))
                                predicted_opposed = opposing_contacts(faces)
                                if center_contacts and predicted_opposed:
                                    _, _, margin_a, onset_a, _ = faces[0]
                                    _, _, margin_b, onset_b, _ = faces[1]
                                    score += .04 * (1. - min(margin_a, margin_b))
                                    score += .04 * abs(onset_a - onset_b) / closure_duration
                                if contact_height_weight and predicted_opposed:
                                    # Offset between opposing forces rolls the cube.
                                    score += contact_height_weight * abs(faces[0][4] - faces[1][4])
                                if grasp_choice == previous_grasp_choice:
                                    previous_choice_status = "opposed" if predicted_opposed else "closure_prediction"
                                keep_during_dropout = (stabilize_grasp_choice and grasp_choice == previous_grasp_choice
                                                       and offset_index != 0 and closure_prediction_misses < 8)
                                if not predicted_opposed and np.any(grasp_adjustment) and not keep_during_dropout:
                                    continue
                                score += .25 * np.linalg.norm(grasp_adjustment) if predicted_opposed else .035
                            else:
                                keep_during_dropout = False
                            if screen_endpoint and reach_visibility_score:
                                mujoco.mj_kinematics(collision_model, collision_state)
                                for ray, distance in zip(cube_rays, ray_lengths, strict=True):
                                    hit = mujoco.mj_ray(collision_model, collision_state, origin, ray,
                                                        hand_ray_group, True, -1, None)
                                    blocked_rays += int(0. <= hit < distance)
                                score += .012 * blocked_rays
                            if target_rays is not None:
                                increment = reach_increment if phase == "reach" else .06
                                next_command = goals[arm] + np.clip(solution - goals[arm], -increment, increment)
                                for arm_pose in (solution, next_command,
                                                 (encoders[arm] + next_command) / 2.):
                                    kinematics.qpos[addresses[arm]] = arm_pose
                                    mujoco.mj_kinematics(calibration, kinematics)
                                    mujoco.mj_comPos(calibration, kinematics)
                                    occluded = sum(
                                        0. <= mujoco.mj_ray(calibration, kinematics, ray_origin, ray,
                                                           visibility_geom_groups, True, -1, None) < length - .006
                                        for ray, length in zip(target_rays, lengths, strict=True))
                                    blocked_rays += occluded
                                    visibility_blocked_candidates += int(occluded >= 3)
                                score += .065 * blocked_rays + .12 * np.linalg.norm(grasp_adjustment)
                            retain_choice = (stabilize_grasp_choice and grasp_choice == previous_grasp_choice
                                             and blocked_rays <= 2 and (predicted_opposed or keep_during_dropout))
                            ranking = (using_depth_detour, path_fraction < 1., not retain_choice,
                                       score + .1 * (1. - path_fraction))
                            if best_order is None or ranking < best_order:
                                best_order = ranking
                                best = (score, solution, candidate_target, error, yaw_offset, task_jacobian.copy(),
                                        predicted_opposed, grasp_choice, path_fraction, using_depth_detour)
                    if best is None:
                        if screen_depth_path:
                            state, origin, axes = camera_kinematic_state(calibration, "head_rgbd", names, obs)
                            mujoco.mj_comPos(calibration, state)
                            blockers = Counter()
                            geom_id = np.empty(1, dtype=np.int32)
                            k = obs.intrinsics
                            for x, y, depth, _ in depth_conflicts:
                                optical_ray = np.array([(x - k[0, 2]) / k[0, 0],
                                                        (y - k[1, 2]) / k[1, 1], 1.])
                                ray = axes @ (optical_ray / np.linalg.norm(optical_ray))
                                hit = mujoco.mj_ray(calibration, state, origin, ray,
                                                    visibility_geom_groups, True, -1, geom_id)
                                if hit >= 0. and abs(hit * (ray @ axes[:, 2]) - depth) <= .018:
                                    name = calibration.body(int(calibration.geom_bodyid[geom_id[0]])).name
                                    blockers[name] += 1
                                else:
                                    blockers["not_explained_by_robot"] += 1
                            (output / "reach_depth_blockers.json").write_text(json.dumps(dict(blockers), indent=2))
                        first_failure = ("reach:no_depth_verified_trajectory" if screen_depth_path
                                         else "reach:no_clear_grasp_endpoint")
                        break
                    (_, solution, target, error, chosen_yaw, task_jacobian, predicted_opposed,
                     grasp_choice, path_fraction, using_depth_detour) = best
                    if using_depth_detour:
                        depth_trajectory_checks["detour_selected"] += 1
                        grasp_estimate = None
                    if active_view_retry and phase == "reach" and target_rays is not None:
                        last_visible_reach_yaw = chosen_yaw
                    if visible_surface is not None and not using_depth_detour:
                        grasp_estimate = FinalGraspEstimate(
                            obs.timestamp, visible_surface, target.copy(),
                            (Rotation.from_euler("z", chosen_yaw) * wrist_goal_rotation).as_quat(),
                        )
                    if phase == "reach":
                        grasp_choice_changes += int(previous_grasp_choice is not None
                                                   and grasp_choice != previous_grasp_choice)
                        if predicted_opposed or grasp_choice != previous_grasp_choice:
                            closure_prediction_misses = 0
                        else:
                            closure_prediction_misses += 1
                        previous_grasp_choice = grasp_choice
                        predicted_opposed_updates += int(predicted_opposed)
                        alternative_wrist_updates += int(chosen_yaw != 0.)
                        measured_error = target - measured_wrist_position
                        reach_error = float(np.linalg.norm(measured_error))
                        reach_error_xyz = measured_error.tolist()
                        arm_rate = float(np.linalg.norm(filtered_arm_velocity))
                        settled = reach_error <= .025 and arm_rate <= .20 and path_fraction == 1. and not using_depth_detour
                        closure_ready = predicted_opposed
                        if measured_closure and reverse_arm_command is None:
                            collision_state.qpos[collision_arm_addresses] = encoders[arm]
                            closure_ready = opposing_contacts(
                                closure_faces(encoders, Rotation.from_euler("z", -cube_yaw)))
                        settled_frames = settled_frames + 1 if settled and reverse_arm_command is None else 0
                        if reach_lean and side_center is not None:
                            # Stabilize the waist during low reaches so the wrist
                            # does not have to track a moving shoulder frame.
                            reach_waist_active = target[2] < .105
                        reach_solution_error = error
                        at_limit = np.isclose(solution, lower, atol=.002) | np.isclose(solution, upper, atol=.002)
                        reach_limits = [names[i] for i in arm[at_limit]]
                        reach_trace.append({
                            "time_s": float(data.time),
                            "wrist_target_base_m": target.tolist(),
                            "encoder_wrist_base_m": measured_wrist_position.tolist(),
                            "ik_position_error_m": error,
                            "max_arm_encoder_rate_rad_s": float(np.max(abs(encoder_velocity[arm]))),
                            "arm_encoder_rate_norm_rad_s": float(np.linalg.norm(encoder_velocity[arm])),
                            "settling_rate_rad_s": arm_rate,
                            "grasp_choice": grasp_choice,
                            "predicted_opposed": predicted_opposed,
                            "closure_ready": closure_ready,
                            "reversing_reach": reverse_arm_command is not None,
                            "verified_path_fraction": path_fraction,
                            "previous_grasp_choice_status": previous_choice_status,
                            "joints_at_limit": reach_limits,
                            "evaluation_cube_world_m": data.xpos[cube].tolist(),
                        })
                        if cube_fit is not None:
                            evaluation_root = Rotation.from_quat(data.qpos[3:7], scalar_first=True)
                            actual_center = evaluation_root.inv().apply(data.xpos[cube] - data.qpos[:3])
                            reach_trace[-1]["evaluation_proxy_center_error_m"] = float(
                                np.linalg.norm(cube_fit[0] - actual_center))
                    increment = reach_increment if phase == "reach" else .06
                    if phase == "place":
                        increment *= place_update_fraction
                    command_start = encoders[arm] if screen_depth_path else goals[arm]
                    delta = solution - command_start
                    if screen_depth_path and (depth_prefix or using_depth_detour):
                        # Stay on the interpolation checked above.
                        next_goal = command_start + delta * min(1., increment / max(np.max(abs(delta)), 1e-8))
                    else:
                        next_goal = command_start + np.clip(delta, -increment, increment)
                    if reverse_arm_command is not None:
                        next_goal = encoders[arm] + np.clip(
                            reverse_arm_command - encoders[arm], -reach_increment, reach_increment)
                    elif screen_descent and phase == "reach":
                        cube_center, cube_yaw, halfsize = cube_fit
                        cube_inverse = Rotation.from_euler("z", cube_yaw).inv()
                        candidates = [next_goal]
                        retreat_candidates = []
                        routed_goal = None
                        if route_grasp:
                            current = encoders[arm]
                            floor_height = None if minimum_height is None else min(
                                measured_wrist_position[2], minimum_height - .010)
                            if mesh_segment_clear(current, solution, floor_height):
                                routed_goal = solution
                            else:
                                midpoint = (current + solution) / 2.
                                offsets = np.r_[np.eye(len(arm)), -np.eye(len(arm))]
                                waypoints = [np.clip(midpoint + radius * direction, lower, upper)
                                             for radius in (.24, .42) for direction in offsets]
                                waypoints.sort(key=lambda q: np.linalg.norm(q - current) + np.linalg.norm(q - solution))
                                for waypoint in waypoints:
                                    if (mesh_segment_clear(current, waypoint, floor_height)
                                            and mesh_segment_clear(waypoint, solution, floor_height)):
                                        routed_goal = waypoint
                                        break
                            if routed_goal is not None:
                                motion = routed_goal - current
                                scale = min(1., increment / max(float(np.max(abs(motion))), 1e-8))
                                candidates.insert(0, current + scale * motion)
                        if detour_descent:
                            candidates.extend(encoders[arm] + scale * (next_goal - encoders[arm])
                                              for scale in (.75, .50, .25))
                            # Explore short alternative motions in the space
                            # that approximately preserves wrist position.
                            linear = task_jacobian[:3]
                            _, _, basis = np.linalg.svd(linear, full_matrices=True)
                            for direction in basis[3:]:
                                for sign in (-1., 1.):
                                    candidate = next_goal + sign * .055 * direction
                                    bounded = np.clip(candidate, goals[arm] - increment, goals[arm] + increment)
                                    candidates.append(np.clip(bounded, lower, upper))
                            # Try retreating above or to the side of the
                            # observed object if null-space motion is blocked.
                            kinematics.qpos[addresses[arm]] = encoders[arm]
                            mujoco.mj_kinematics(calibration, kinematics)
                            mujoco.mj_comPos(calibration, kinematics)
                            mujoco.mj_jacBody(calibration, kinematics, jacobian, None, calibrated_wrist)
                            local_jacobian = jacobian[:, velocity_indices]
                            inverse = local_jacobian.T @ np.linalg.inv(
                                local_jacobian @ local_jacobian.T + .004 * np.eye(3))
                            for retreat in ([0., 0., .035], [-.025, 0., .02],
                                            [0., -.035, .02], [0., .035, .02]):
                                delta = np.clip(inverse @ retreat, -.055, .055)
                                retreat_candidates.append(np.clip(encoders[arm] + delta, lower, upper))
                            candidates.extend(retreat_candidates)
                        support_rejections_before_sweep = support_sweep_rejections
                        for candidate_index, candidate in enumerate(candidates):
                            sample_count = 8 if mesh_descent else 4
                            for fraction in np.linspace(1. / sample_count, 1., sample_count):
                                kinematics.qpos[addresses[arm]] = (
                                    (1. - fraction) * encoders[arm] + fraction * candidate)
                                mujoco.mj_kinematics(calibration, kinematics)
                                wrist_pose = Rotation.from_matrix(kinematics.xmat[calibrated_wrist].reshape(3, 3))
                                samples = cube_inverse.apply(wrist_pose.apply(open_hand_vertices)
                                                             + kinematics.xpos[calibrated_wrist] - cube_center)
                                if np.any(np.all(abs(samples) <= halfsize + .003, axis=1)):
                                    break
                                if mesh_descent:
                                    if not mesh_pose_clear(kinematics.qpos[addresses[arm]]):
                                        break
                            else:
                                next_goal = candidate
                                detour_updates += int(candidate_index > 0)
                                grasp_route_updates += int(routed_goal is not None and candidate_index == 0)
                                break
                        else:
                            escape = next((target for target in retreat_candidates
                                           if mesh_descent and mesh_retreat_clear(encoders[arm], target)), None)
                            if escape is None:
                                first_failure = ("reach:no_clear_sweep_above_observed_support"
                                                 if support_sweep_rejections > support_rejections_before_sweep
                                                 else "reach:joint_sweep_intersects_cube")
                                break
                            next_goal = escape
                            detour_updates += 1
                            mesh_escape_updates += 1
                    # Hold the measured pose at the start of confirmation. A
                    # previous target may still command motion toward the table.
                    hold_grasp_wrist = (phase == "reach" and settle_grasp_wrist
                                        and reverse_arm_command is None and closure_ready
                                        and reach_error <= .025 and mesh_pose_clear(encoders[arm]))
                    if hold_grasp_wrist:
                        goals[arm] = encoders[arm]
                        grasp_wrist_hold_updates += 1
                    elif confirm_release:
                        if aligned_place_frames == 1:
                            goals[arm] = encoders[arm]
                            commanded_place_wrist = measured_wrist_position.copy()
                    else:
                        if reverse_occluded_reach and phase == "reach" and reverse_arm_command is None:
                            screened_arm_commands.append(goals[arm].copy())
                        if target_rays is not None:
                            visible_arm_commands.append(
                                encoders.copy() if cartesian_wrist_reference else encoders[arm].copy())
                        goals[arm] = next_goal
                    if cartesian_wrist_reference and reverse_arm_command is None and not confirm_release:
                        # Retain screened IK joint paths by projecting their next
                        # waypoint. For ordinary reaches command the base-frame
                        # pose directly so torso motion cannot move the reference.
                        reference_rotation = Rotation.from_euler("z", chosen_yaw) * wrist_goal_rotation
                        if screen_endpoint or screen_depth_path or hold_grasp_wrist:
                            kinematics.qpos[addresses] = encoders
                            kinematics.qpos[addresses[arm]] = goals[arm]
                            mujoco.mj_kinematics(calibration, kinematics)
                            two_point.command(
                                kinematics.xpos[calibrated_wrist],
                                Rotation.from_matrix(kinematics.xmat[calibrated_wrist].reshape(3, 3)),
                            )
                        else:
                            max_step = .008 if gentle_transfer and phase == "place" else .025
                            two_point.command(target, reference_rotation, max_step=max_step)
                    if phase == "place" and placement_estimate_trace and (
                            placement_estimate_trace[-1]["time_s"] == float(data.time)):
                        placement_estimate_trace[-1].update(
                            descending=place_descent,
                            measured_wrist_height_m=float(measured_wrist_position[2]),
                            requested_wrist_height_m=float(target[2]),
                            encoder_wrist_position_m=measured_wrist_position.tolist(),
                            requested_wrist_position_m=target.tolist(),
                            ik_position_error_m=error,
                        )
                    if phase == "reach":
                        reach_command_gap = float(np.linalg.norm(solution - goals[arm]))
                desired = goals.copy()
                finger_mask = closed != initial
                closure = preclosure if phase in {"pregrasp", "above_object", "reach"} else 0.
                if phase == "close":
                    closure = preclosure + (1. - preclosure) * min(1., step * model.opt.timestep / closure_ramp)
                elif phase in {"lift", "inspect", "place"}:
                    closure = 1.
                desired[finger_mask] = initial[finger_mask] + closure * (closed - initial)[finger_mask]
                if phase in {"close", "lift", "inspect", "place"}:
                    desired += closure * (grip_target - closed)
                if phase == "place" and transfer_index_relief:
                    relief = transfer_index_relief * (1. - index_recovery) * min(1., step * model.opt.timestep / .40)
                    desired[index_joints] += relief * (initial[index_joints] - desired[index_joints])
                if phase == "place" and placement_preload_active:
                    desired[grip_joints] = preload_targets
                if phase == "close" and thumb_delay:
                    elapsed = step * model.opt.timestep
                    thumb_closure = preclosure + (1. - preclosure) * np.clip(
                        (elapsed - thumb_delay) / closure_ramp, 0., 1.)
                    desired[thumb_mask] = initial[thumb_mask] + thumb_closure * (closed - initial)[thumb_mask]
                if opposed_closure and phase in {"close", "lift", "inspect", "place"}:
                    desired[index_joints] = initial[index_joints]
                if latch_pinch and phase == "close" and latched_fingers is None:
                    elapsed = step * model.opt.timestep
                    closing_direction = np.sign(grip_target[grip_joints] - initial[grip_joints])
                    resistance = (desired[grip_joints] - encoders[grip_joints]) * closing_direction
                    resisted = (elapsed >= thumb_delay + .115 and np.all(resistance >= .055)
                                and np.all(abs(encoder_velocity[grip_joints]) < 1.8))
                    pinch_resistance_steps = pinch_resistance_steps + 1 if resisted else 0
                    if pinch_resistance_steps >= 4:
                        latched_fingers = desired.copy()
                        remaining = grip_target[grip_joints] - desired[grip_joints]
                        applied_pinch_preload = np.clip(remaining, -pinch_preload, pinch_preload)
                        latched_fingers[grip_joints] += applied_pinch_preload
                        pinch_latch_time = elapsed
                if latched_fingers is not None and phase in {"close", "lift", "inspect", "place"}:
                    desired[finger_mask] = latched_fingers[finger_mask]
                kinematics.qpos[addresses] = encoders
                mujoco.mj_kinematics(calibration, kinematics)
                mujoco.mj_comPos(calibration, kinematics)
                mujoco.mj_rne(calibration, kinematics, 0, gravity_torque)
                torque = 35. * (desired - encoders) - 1.2 * encoder_velocity
                torque[arm] = (arm_gain * (desired[arm] - encoders[arm])
                               - 1.2 * np.sqrt(arm_gain / 35.) * encoder_velocity[arm]
                               + gravity_torque[velocity_indices])
                if free_standing:
                    kinematics.qpos[3:7] = standing_attitude.as_quat(scalar_first=True)
                    mujoco.mj_kinematics(calibration, kinematics)
                    mujoco.mj_comPos(calibration, kinematics)
                    mujoco.mj_rne(calibration, kinematics, 0, gravity_torque)
                    sole_z = kinematics.geom_xpos[soles, 2] - calibration.geom_size[soles, 0] + base_height
                    near_floor = np.abs(sole_z) <= .025
                    support_soles = soles[near_floor]
                    if len(support_soles):
                        support_heights = sole_z[near_floor]
                        support_soles = support_soles[support_heights <= support_heights.min() + .025]
                    unsupported_stance_steps += int(not len(support_soles))
                    support_key = tuple(support_soles)
                    if support_key != previous_support_soles:
                        previous_com_offset = None
                        relative_com_velocity.fill(0.)
                        previous_support_soles = support_key
                    offsets = kinematics.geom_xpos[support_soles, :2] - kinematics.subtree_com[calibrated_pelvis, :2]
                    force_direction = np.array([0., 0., 1.])
                    if stance_feedback and len(support_soles):
                        sole_centers = kinematics.geom_xpos[support_soles]
                        com_offset = -offsets.mean(axis=0)
                        if previous_com_offset is not None:
                            measured_rate = (com_offset - previous_com_offset) / model.opt.timestep
                            relative_com_velocity = .90 * relative_com_velocity + .10 * np.clip(measured_rate, -1., 1.)
                        previous_com_offset = com_offset
                        acceleration = np.clip(-5. * com_offset - 2.5 * relative_com_velocity, -1.8, 1.8)
                        peak_stance_acceleration = max(peak_stance_acceleration, float(np.linalg.norm(acceleration)))
                        com_height = kinematics.subtree_com[calibrated_pelvis, 2] - sole_centers[:, 2].mean()
                        force_direction[:2] = acceleration / -model.opt.gravity[2]
                        offsets = offsets + com_height * force_direction[:2]
                    if len(support_soles):
                        normal_forces, _ = nnls(
                            np.vstack((np.ones(len(support_soles)), 4. * offsets.T)), [robot_weight, 0., 0.])
                        for sole, force in zip(support_soles, normal_forces, strict=True):
                            mujoco.mj_jacGeom(calibration, kinematics, standing_jacobian, None, int(sole))
                            gravity_torque -= standing_jacobian.T @ (force * force_direction)
                    torque[legs] = (110. * (desired[legs] - encoders[legs]) - 4. * encoder_velocity[legs]
                                    + gravity_torque[leg_dofs])
                    kinematics.qpos[3:7] = [1., 0., 0., 0.]
                if two_point is not None:
                    if data.time + 1e-8 >= next_policy_update:
                        two_point.update(encoders, encoder_velocity, desired[arm])
                        next_policy_update += policy_ticks * model.opt.timestep
                    torque[two_point.indices] = two_point.torque(encoders, encoder_velocity)
                if pinch_feedback is not None and phase in ("reach", "close", "lift"):
                    # Only track an active command. A visibility retreat must
                    # never acquire an extra forward force.
                    elapsed = step * model.opt.timestep
                    if phase == "reach":
                        # Reduce extra impedance when the wrist already leads
                        # its command. Freeze only the scalar gain for closure.
                        if adapt_feedback and step == round(.30 / model.opt.timestep):
                            lead = kinematics.xpos[calibrated_wrist, 0] - two_point.right_position[0]
                            feedback_gain = float(np.clip((.015 - lead) / .008, 0., 1.))
                            if brake_feedback is not None and lead > .018:
                                feedback_braking = True
                                feedback_gain = float(np.clip((lead - .018) / .004, 0., 1.))
                        weight = np.clip((elapsed - .35) / .30, 0., 1.) if side_center is not None else 0.
                    elif phase == "lift":
                        weight = max(0., 1. - elapsed / .15)
                    else:
                        weight = 1.
                    jac = np.zeros((3, calibration.nv))
                    mujoco.mj_jacBody(calibration, kinematics, jac, None, calibrated_wrist)
                    arm_jac = jac[:, velocity_indices]
                    feedback = brake_feedback if feedback_braking else pinch_feedback
                    correction = feedback(
                        two_point.right_position, kinematics.xpos[calibrated_wrist],
                        arm_jac, encoder_velocity[arm],
                    )
                    torque[arm] += feedback_gain * weight * correction
                if ((level_place and phase in {"place", "release"})
                        or (reach_waist_active and phase in {"reach", "close", "lift"})):
                    torque[place_waist_index] = (
                        110. * (place_waist_pitch - encoders[place_waist_index])
                        - 4. * encoder_velocity[place_waist_index])
                data.ctrl[:] = np.clip(torque, *model.actuator_ctrlrange.T)
                mujoco.mj_step(model, data)
                if record_frame is not None:
                    record_frame(model, data, camera, phase)
                # Independent evaluator. Its measurements never select commands.
                if free_standing and (data.qpos[2] < .45 or data.xmat[pelvis, 8] < .65):
                    fall_time = float(data.time)
                    first_failure = f"{phase}:fall"
                    break
                if phase in {"pregrasp", "above_object", "reach"}:
                    reach_saturation.update(names[i] for i in arm
                                            if abs(data.ctrl[i] - torque[i]) > 1e-6)
                    collisions = set()
                    for contact in data.contact:
                        bodies = {int(model.geom_bodyid[geom]) for geom in contact.geom if geom >= 0}
                        if bodies & arm_bodies and cube not in bodies:
                            pair = " / ".join(sorted(model.body(i).name for i in bodies))
                            collisions.add(f"{phase}: {pair}")
                    reach_collisions.update(collisions)
                touching = set()
                thumb_normals, finger_normals = [], []
                lift_contacts = []
                if phase == "lift":
                    wrist_z = float(data.xpos[wrist, 2])
                    if lift_start_wrist_z is None:
                        lift_start_wrist_z = wrist_z
                    peak_wrist_lift = max(peak_wrist_lift, wrist_z - lift_start_wrist_z)
                for contact_index, contact in enumerate(data.contact):
                    bodies = {int(model.geom_bodyid[geom]) for geom in contact.geom if geom >= 0}
                    if (phase == "place" and cube in bodies
                            and support_geoms.intersection(data.contact[contact_index].geom)):
                        if first_place_table_contact is None:
                            first_place_table_contact = step * model.opt.timestep
                    if cube in bodies:
                        for body in bodies & hand_bodies:
                            name = model.body(body).name
                            touching.add(name)
                            mujoco.mj_contactForce(model, data, contact_index, contact_force)
                            key = f"{phase}: {name}"
                            peak_contact_normal_n[key] = max(peak_contact_normal_n.get(key, 0.),
                                                             float(contact_force[0]))
                            normal = contact.frame[:3].copy()
                            if model.geom_bodyid[contact.geom[0]] == cube:
                                normal *= -1.
                            if phase == "lift":
                                cube_frame = data.xmat[cube].reshape(3, 3).T
                                lift_contacts.append({
                                    "link": name,
                                    "cube_local_position_m": (cube_frame @ (contact.pos - data.xpos[cube])).tolist(),
                                    "cube_local_normal": (cube_frame @ normal).tolist(),
                                    "normal_force_n": float(contact_force[0]),
                                })
                            if "thumb" in name:
                                thumb_normals.append(normal)
                            elif "index" in name or "middle" in name:
                                finger_normals.append(normal)
                if touching:
                    contact_steps += 1
                    phase_contacts.update(f"{phase}: {name}" for name in touching)
                    if thumb_normals and finger_normals:
                        opposed_contacts[phase] += 1
                        if phase == "place":
                            last_place_bilateral_contact = step * model.opt.timestep
                        dot = float(np.min(np.asarray(thumb_normals) @ np.asarray(finger_normals).T))
                        most_opposed_normal_dot[phase] = min(most_opposed_normal_dot.get(phase, 1.), dot)
                        if dot < -.5:
                            facing_contacts[phase] += 1
                lift = float(data.xpos[cube, 2] - initial_height)
                if phase == "lift":
                    lift_trace.append({"t_s": step * model.opt.timestep,
                                       "cube_lift_m": lift,
                                       "wrist_lift_m": wrist_z - lift_start_wrist_z,
                                       "contacts": lift_contacts})
                if phase == "place" and step % 10 == 0:
                    # Compare the same encoder residual available to the
                    # controller with independent contact labels offline.
                    placement_grip_trace.append({
                        "t_s": step * model.opt.timestep,
                        "finger_position_error_rad": (desired - encoders)[finger_mask].tolist(),
                        "monitored_grip_actuator_saturated": (
                            abs(data.ctrl[grip_joints] - torque[grip_joints]) > 1e-6).tolist(),
                        "thumb_contact": bool(thumb_normals),
                        "other_finger_contact": bool(finger_normals),
                    })
                if phase == "close" and step % 5 == 0:
                    closure_trace.append({
                        "t_s": step * model.opt.timestep,
                        "finger_target_rad": desired[grip_joints].tolist(),
                        "finger_encoder_rad": encoders[grip_joints].tolist(),
                        "finger_velocity_rad_s": encoder_velocity[grip_joints].tolist(),
                        "evaluation_thumb_contact": bool(thumb_normals),
                        "evaluation_other_finger_contact": bool(finger_normals),
                    })
                max_lift = max(max_lift, lift)
                hold_steps = hold_steps + 1 if lift >= .05 else 0
                held_contact_steps = held_contact_steps + 1 if touching and lift >= .05 else 0
                longest_hold = max(longest_hold, hold_steps)
                if phase == "release":
                    if release_start_cube_offset is None:
                        release_start_cube_offset = (data.xpos[cube] - data.xpos[marker]).tolist()
                    release_steps += 1
                    xy_error = np.linalg.norm(data.xpos[cube, :2] - data.xpos[marker, :2])
                    # Score the full projected object footprint in the marker frame.
                    marker_rotation = data.xmat[marker].reshape(3, 3)
                    cube_rotation = marker_rotation.T @ data.xmat[cube].reshape(3, 3)
                    offset = marker_rotation.T @ (data.xpos[cube] - data.xpos[marker])
                    if object_vertices is None:
                        half_width = .04 * np.sum(abs(cube_rotation[:2]), axis=1)
                        inside = np.all(abs(offset[:2]) + half_width < .065)
                    else:
                        footprint = object_vertices @ cube_rotation[:2].T + offset[:2]
                        inside = np.all(abs(footprint) < .065)
                    at_rest = np.linalg.norm(data.qvel[cube_dof:cube_dof + 3]) < .02
                    at_rest &= np.linalg.norm(data.qvel[cube_dof + 3:cube_dof + 6]) < .2
                    placed = inside and at_rest and xy_error < .036 and abs(lift) < .02
                    final_release_rest_steps = final_release_rest_steps + 1 if placed else 0
                if (phase == "reach" and settled_frames >= 4
                        and (not stabilize_grasp_choice or closure_ready)):
                    break
                if phase == "close" and latched_fingers is not None:
                    break
                if phase == "place" and visual_place and aligned_place_frames >= place_confirm_frames:
                    break
            if phase == "reach" and not first_failure:
                if settled_frames < 4:
                    first_failure = "reach:not_settled"
                elif stabilize_grasp_choice and not closure_ready:
                    first_failure = "reach:no_current_opposed_prediction"
            if phase == "reach":
                grasp_estimate = None
            if phase == "place" and visual_place and not first_failure and aligned_place_frames < place_confirm_frames:
                first_failure = "place:not_aligned"
            if first_failure:
                break
        if first_failure and ":missing_" in first_failure:
            body = marker if first_failure.endswith("_target") else cube
            failure_visibility = evaluate_visibility(model, data, camera, body)
    finally:
        camera.close()
    error = float(np.linalg.norm(data.xpos[cube, :2] - data.xpos[marker, :2]))
    hold = (hold_steps if task == "lift_hold" else longest_hold) * model.opt.timestep
    rest_seconds = final_release_rest_steps * model.opt.timestep
    first_failure = first_failure or ("contact" if not contact_steps else "lift" if max_lift < .05 else "hold" if hold < 1.
                                     else "placement" if task == "pick_place" and rest_seconds < .25 else None)
    result = {"task": task, "case": case, "object_body": object_body,
              "scalebfm_mode": scalebfm_mode, "scalebfm_updates": two_point.updates if two_point else 0,
              "cartesian_wrist_reference": cartesian_wrist_reference,
              "occluded_finish_checks": dict(occlusion_checks),
              "occluded_approach_yaws_rad": sorted(occluded_yaws),
              "depth_trajectory_checks": dict(depth_trajectory_checks),
              "side_surface_checks": dict(side_fit_checks),
              "index_pinch": index_pinch,
              "level_pinch": level_pinch,
              "reach_lean": reach_lean,
              "gentle_transfer": gentle_transfer,
              "level_place": level_place,
              "simulated_seconds": float(data.time),
              "hidden_object_control_passed": case == "hidden_object"
              and first_failure == "pregrasp:missing_object" and data.time == 0.,
              "release_steps": release_steps, "final_placement_rest_s": rest_seconds,
              "free_standing": free_standing, "floor_updates": floor_updates,
              "approach_lift_m": approach_lift,
              "mesh_descent": mesh_descent,
              "screen_grasp_endpoint": screen_grasp_endpoint,
              "rejected_grasp_endpoints": rejected_grasp_endpoints,
              "route_grasp": route_grasp, "grasp_route_updates": grasp_route_updates,
              "rank_closure": rank_closure, "predicted_opposed_updates": predicted_opposed_updates,
              "stabilize_grasp_choice": stabilize_grasp_choice, "grasp_choice_changes": grasp_choice_changes,
              "opposed_closure": opposed_closure, "center_contacts": center_contacts, "measured_closure": measured_closure,
              "settle_filter_seconds": settle_filter_seconds,
              "preserve_lift_wrist": preserve_lift_wrist,
              "closure_proxy_margin_m": closure_proxy_margin,
              "lower_grasp_candidates": lower_grasp_candidates,
              "two_finger_target": two_finger_target,
              "closure_ramp_s": closure_ramp,
              "latch_pinch": latch_pinch, "pinch_latch_time_s": pinch_latch_time,
              "pinch_preload_rad": pinch_preload,
              "applied_pinch_preload_rad": (
                  None if applied_pinch_preload is None else dict(zip(
                      (names[index] for index in grip_joints), applied_pinch_preload.tolist(), strict=True))),
              "stance_feedback": stance_feedback, "peak_stance_acceleration_m_s2": peak_stance_acceleration,
              "unsupported_stance_steps": unsupported_stance_steps,
              "floor_failure": floor_failure, "fall_time_s": fall_time,
              "root_drift_m": float(np.linalg.norm(data.qpos[:2] - initial_root[:2])) if free_standing else None,
              "evaluation_final_root_height_m": float(data.qpos[2]) if free_standing else None,
              "evaluation_final_root_euler_deg": (
                  Rotation.from_quat(data.qpos[3:7], scalar_first=True).as_euler("xyz", degrees=True).tolist()
                  if free_standing else None),
              "marker_reveal_updates": reveal_updates,
              "place_servo_updates": place_servo_updates, "held_fit_updates": held_fit_updates,
              "held_center_prior_weight": held_center_prior_weight,
              "pinch_updates": pinch_updates,
              "footprint_fit_updates": footprint_fit_updates,
              "footprint_window": footprint_window,
              "steady_footprint": steady_footprint,
              "placement_yaw_updates": placement_yaw_updates,
              "yaw_near_marker": yaw_near_marker,
              "footprint_yaw": footprint_yaw,
              "placement_yaw_limit_rad": placement_yaw_limit,
              "place_seconds": place_seconds,
              "descent_grace_s": descent_grace,
              "level_held": level_held,
              "guard_descent": guard_descent,
              "retreat_descent": retreat_descent,
              "isolate_support": isolate_support,
              "transfer_index_relief": transfer_index_relief,
              "index_recovery_updates": index_recovery_updates,
              "descent_votes": descent_votes,
              "marker_fit_updates": marker_fit_updates,
              "held_face_updates": held_face_updates,
              "registration_updates": registration_updates,
              "approach_registration_updates": approach_registration_updates,
              "registered_sweep": registered_sweep, "registered_sweep_updates": registered_sweep_updates,
              "registration_allow_tilt": register_tilt,
              "inspect_held": inspect_held,
              "aligned_place_frames": aligned_place_frames,
              "place_descended": entered_descent, "peak_cube_slip_in_wrist_m": peak_cube_slip,
              "place_gain": place_gain,
              "placement_hover_gap_m": placement_hover_gap,
              "descent_gain": descent_gain,
              "place_observation_ticks": place_observation_ticks,
              "hold_release_confirmation": hold_release_confirmation,
              "sweep_support_clearance": sweep_support_clearance,
              "grasp_wrist_hold_updates": grasp_wrist_hold_updates,
              "support_sweep_rejections": support_sweep_rejections,
              "support_escape_updates": support_escape_updates,
              "near_surface_step_m": near_surface_step,
              "slow_descent_gap_m": slow_descent_gap,
              "descent_orientation_weight": descent_orientation_weight,
              "center_rotation_compensation": center_rotation_compensation,
              "level_before_descent": level_before_descent,
              "scale_descent_speed": scale_descent_speed,
              "anchor_descent_xy": anchor_descent_xy,
              "preserve_descent_wrist": preserve_descent_wrist,
              "slip_preload_rad": slip_preload, "placement_preload_updates": placement_preload_updates,
              "hold_transfer_height": hold_transfer_height,
              "corner_descent": corner_descent, "low_corner_updates": low_corner_updates,
              "placement_retries": placement_retries,
              "smooth_place": smooth_place, "transfer_yaw_rad": transfer_yaw,
              "grip_gate_samples": grip_gate_samples, "last_grip_gate_errors_rad": grip_gate_errors,
              "first_place_cube_table_contact_s": first_place_table_contact,
              "last_place_bilateral_contact_s": last_place_bilateral_contact,
              "last_place_delta_m": last_place_delta,
              "release_start_cube_offset_m": release_start_cube_offset,
              "palm_yaw_deg": palm_yaw_deg, "wrist_standoff_m": wrist_standoff_m, "reach_increment_rad": reach_increment, "arm_gain": arm_gain, "max_lift_m": max_lift, "hold_s": hold, "placement_error_m": error,
              "feedback_gain": feedback_gain, "feedback_braking": feedback_braking,
              "final_contact_lift_s": held_contact_steps * model.opt.timestep,
              "contact_steps": contact_steps, "last_reach_error_m": reach_error, "preclosure": preclosure,
              "phase_contact_steps": dict(phase_contacts), "opposed_contact_steps": dict(opposed_contacts),
              "thumb_delay_s": thumb_delay, "thumb_base_rad": thumb_base, "lift_ramp_s": lift_ramp,
              "encoder_lift_height_m": encoder_lift_height,
              "hover_raise_deadband_m": hover_raise_deadband,
              "level_placement_geometry": level_placement_geometry,
              "match_contact_height": match_contact_height,
              "registered_sweep_fallback": registered_sweep_fallback,
              "reach_reversal_updates": reach_reversal_updates,
              "visibility_recovery_updates": visibility_recovery_updates,
              "visibility_reacquisitions": visibility_reacquisitions,
              "visibility_blocked_candidates": visibility_blocked_candidates,
              "mesh_escape_updates": mesh_escape_updates,
              "reach_visibility_score": reach_visibility_score,
              "fit_marker_in_floor_frame": fit_marker_in_floor_frame,
              "require_square_marker": require_square_marker,
              "marker_fit_recovery_updates": marker_fit_recovery_updates,
              "dominant_marker_plane": dominant_marker_plane,
              "centered_footprint_yaw": centered_footprint_yaw,
              "footprint_tilt_updates": footprint_tilt_updates,
              "footprint_tilt_step_rad": tilt_for_footprint,
              "placement_smoothing_gain": placement_smoothing_gain,
              "direct_aligned_descent": direct_aligned_descent,
              "prioritize_footprint_axis": prioritize_footprint_axis,
              "grasp_pitch_rad": grasp_pitch, "middle_curl_scale": middle_curl,
              "index_curl_scale": index_curl, "grasp_shift_y_m": grasp_shift_y,
              "facing_contact_steps": dict(facing_contacts),
              "most_opposed_normal_dot": most_opposed_normal_dot,
              "peak_contact_normal_n": peak_contact_normal_n, "peak_wrist_lift_m": peak_wrist_lift,
              "top_fit_updates": top_fit_updates, "partial_face_updates": partial_face_updates,
              "face_alignment_updates": face_alignment_updates,
              "slew_alignment": slew_alignment,
              "screened_descent_updates": screened_updates,
              "detour_updates": detour_updates, "alternative_wrist_updates": alternative_wrist_updates,
              "last_reach_error_xyz_m": reach_error_xyz,
              "last_reach_ik_error_m": reach_solution_error, "reach_joints_at_limit": reach_limits,
              "last_reach_command_gap_rad": reach_command_gap, "settled_reach_frames": settled_frames,
              "reach_torque_saturation_steps": dict(reach_saturation),
              "reach_collision_steps": dict(reach_collisions),
              "first_failure": first_failure, "failure_visibility": failure_visibility,
              "success": first_failure is None}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    if lift_trace:
        (output / "lift_evaluation.json").write_text(json.dumps(lift_trace) + "\n")
    if placement_estimate_trace:
        (output / "placement_evaluation.json").write_text(json.dumps(placement_estimate_trace) + "\n")
    if placement_grip_trace:
        (output / "placement_grip_evaluation.json").write_text(json.dumps(placement_grip_trace) + "\n")
    if closure_trace:
        (output / "closure_evaluation.json").write_text(json.dumps(closure_trace) + "\n")
    if reach_trace:
        (output / "reach_evaluation.json").write_text(json.dumps(reach_trace) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--palm-yaw-deg", type=float, default=0.)
    parser.add_argument("--wrist-standoff-m", type=float, default=.10)
    parser.add_argument("--fingertip-target", action="store_true")
    parser.add_argument("--high-resolution", action="store_true")
    parser.add_argument("--tabletop-clearance", action="store_true")
    parser.add_argument("--sweep-support-clearance", action="store_true")
    parser.add_argument("--settle-grasp-wrist", action="store_true")
    parser.add_argument("--reach-increment", type=float, default=.025)
    parser.add_argument("--arm-gain", type=float, default=35.)
    parser.add_argument("--preclosure", type=float, default=0.)
    parser.add_argument("--fit-top", action="store_true")
    parser.add_argument("--partial-face", action="store_true")
    parser.add_argument("--encoder-lift", action="store_true")
    parser.add_argument("--thumb-delay", type=float, default=0.)
    parser.add_argument("--thumb-base", type=float, default=0.)
    parser.add_argument("--grasp-pitch", type=float, default=0.)
    parser.add_argument("--approach-lift", type=float, default=0.)
    parser.add_argument("--middle-curl", type=float, default=1.)
    parser.add_argument("--index-curl", type=float, default=1.)
    parser.add_argument("--grasp-shift-y", type=float, default=0.)
    parser.add_argument("--lift-ramp", type=float, default=0.)
    parser.add_argument("--align-faces", action="store_true")
    parser.add_argument("--slew-alignment", action="store_true")
    parser.add_argument("--screen-descent", action="store_true")
    parser.add_argument("--mesh-descent", action="store_true")
    parser.add_argument("--registered-sweep", action="store_true")
    parser.add_argument("--screen-grasp-endpoint", action="store_true")
    parser.add_argument("--route-grasp", action="store_true")
    parser.add_argument("--rank-closure", action="store_true")
    parser.add_argument("--stabilize-grasp-choice", action="store_true")
    parser.add_argument("--opposed-closure", action="store_true")
    parser.add_argument("--center-contacts", action="store_true")
    parser.add_argument("--measured-closure", action="store_true")
    parser.add_argument("--settle-filter-seconds", type=float, default=0.)
    parser.add_argument("--preserve-lift-wrist", action="store_true")
    parser.add_argument("--closure-proxy-margin", type=float, default=.003)
    parser.add_argument("--lower-grasp-candidates", action="store_true")
    parser.add_argument("--two-finger-target", action="store_true")
    parser.add_argument("--closure-ramp", type=float, default=.65)
    parser.add_argument("--latch-pinch", action="store_true")
    parser.add_argument("--pinch-preload", type=float, default=0.)
    parser.add_argument("--detour-descent", action="store_true")
    parser.add_argument("--case", choices=("nominal", "shifted_object", "shifted_marker", "hidden_object"),
                        default="nominal")
    parser.add_argument("--free-standing", action="store_true")
    parser.add_argument("--stance-feedback", action="store_true")
    parser.add_argument("--reveal-marker", action="store_true")
    parser.add_argument("--visual-place", action="store_true")
    parser.add_argument("--fit-held", action="store_true")
    parser.add_argument("--held-center-prior-weight", type=float, default=.05)
    parser.add_argument("--pinch-place", action="store_true")
    parser.add_argument("--fit-marker", action="store_true")
    parser.add_argument("--fit-held-face", action="store_true")
    parser.add_argument("--inspect-held", action="store_true")
    parser.add_argument("--register-held", action="store_true")
    parser.add_argument("--register-approach", action="store_true")
    parser.add_argument("--choose-wrist", action="store_true")
    parser.add_argument("--footprint-release", action="store_true")
    parser.add_argument("--footprint-window", action="store_true")
    parser.add_argument("--steady-footprint", action="store_true")
    parser.add_argument("--descent-votes", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--align-placement-yaw", action="store_true")
    parser.add_argument("--yaw-near-marker", action="store_true")
    parser.add_argument("--footprint-yaw", action="store_true")
    parser.add_argument("--placement-yaw-limit", type=float, default=.25)
    parser.add_argument("--place-seconds", type=float, default=4.)
    parser.add_argument("--descent-grace", type=float, default=0.)
    parser.add_argument("--level-held", action="store_true")
    parser.add_argument("--guard-descent", action="store_true")
    parser.add_argument("--retreat-descent", action="store_true")
    parser.add_argument("--isolate-support", action="store_true")
    parser.add_argument("--transfer-index-relief", type=float, default=0.)
    parser.add_argument("--recover-index-support", action="store_true")
    parser.add_argument("--register-tilt", action="store_true")
    parser.add_argument("--staged-place", action="store_true")
    parser.add_argument("--grip-gate", action="store_true")
    parser.add_argument("--place-gain", type=float, default=1.)
    parser.add_argument("--placement-hover-gap", type=float, default=0.)
    parser.add_argument("--descent-gain", type=float, default=1.)
    parser.add_argument("--fast-place-observation", action="store_true")
    parser.add_argument("--hold-release-confirmation", action="store_true")
    parser.add_argument("--near-surface-step", type=float, default=.004)
    parser.add_argument("--slow-descent-gap", type=float, default=.035)
    parser.add_argument("--descent-orientation-weight", type=float, default=.04)
    parser.add_argument("--center-rotation-compensation", action="store_true")
    parser.add_argument("--level-before-descent", action="store_true")
    parser.add_argument("--scale-descent-speed", action="store_true")
    parser.add_argument("--anchor-descent-xy", action="store_true")
    parser.add_argument("--preserve-descent-wrist", action="store_true")
    parser.add_argument("--encoder-lift-height", type=float, default=.12)
    parser.add_argument("--hover-raise-deadband", type=float, default=0.)
    parser.add_argument("--level-placement-geometry", action="store_true")
    parser.add_argument("--match-contact-height", type=float, nargs="?", const=.045, default=0.)
    parser.add_argument("--registered-sweep-fallback", action="store_true")
    parser.add_argument("--reverse-occluded-reach", action="store_true")
    parser.add_argument("--reach-visibility-score", action="store_true")
    parser.add_argument("--fit-marker-in-floor-frame", action="store_true")
    parser.add_argument("--require-square-marker", action="store_true")
    parser.add_argument("--raise-for-marker-fit", action="store_true")
    parser.add_argument("--dominant-marker-plane", action="store_true")
    parser.add_argument("--centered-footprint-yaw", action="store_true")
    parser.add_argument("--tilt-for-footprint", type=float, nargs="?", const=.065, default=0.)
    parser.add_argument("--placement-smoothing-gain", type=float, default=.35)
    parser.add_argument("--direct-aligned-descent", action="store_true")
    parser.add_argument("--prioritize-footprint-axis", action="store_true")
    parser.add_argument("--slip-preload", type=float, default=0.)
    parser.add_argument("--hold-transfer-height", action="store_true")
    parser.add_argument("--corner-descent", action="store_true")
    parser.add_argument("--retry-alignment", action="store_true")
    parser.add_argument("--smooth-place", action="store_true")
    parser.add_argument("--transfer-yaw", type=float, default=0.)
    args = parser.parse_args()
    if args.stance_feedback and not args.free_standing:
        parser.error("--stance-feedback requires --free-standing")
    if not 0 < args.arm_gain <= 100:
        parser.error("--arm-gain must be in (0, 100]")
    if not 0 <= args.preclosure < .50:
        parser.error("--preclosure must be in [0, .50)")
    if not 0 <= args.thumb_delay <= .30:
        parser.error("--thumb-delay must be in [0, .30] seconds")
    if not -.5 <= args.thumb_base <= .5:
        parser.error("--thumb-base must be in [-.5, .5] radians")
    if not -.35 <= args.grasp_pitch <= .35:
        parser.error("--grasp-pitch must be in [-.35, .35] radians")
    if not 0. <= args.approach_lift <= .12:
        parser.error("--approach-lift must be in [0, .12] m")
    if not .6 <= args.middle_curl <= 1.4:
        parser.error("--middle-curl must be in [.6, 1.4]")
    if not .6 <= args.index_curl <= 1.4:
        parser.error("--index-curl must be in [.6, 1.4]")
    if not 0. <= args.transfer_index_relief <= 1.:
        parser.error("--transfer-index-relief must be in [0, 1]")
    if args.recover_index_support and not (args.transfer_index_relief and args.register_held):
        parser.error("--recover-index-support requires index relief and held-cube registration")
    if not -.03 <= args.grasp_shift_y <= .03:
        parser.error("--grasp-shift-y must be within ±.03 m")
    if not 0 <= args.lift_ramp <= 3. or (args.lift_ramp and not args.encoder_lift):
        parser.error("--lift-ramp requires --encoder-lift and must be in [0, 3] seconds")
    if args.align_faces and not (args.fit_top and args.fingertip_target):
        parser.error("--align-faces requires --fit-top and --fingertip-target")
    if args.slew_alignment and not args.align_faces:
        parser.error("--slew-alignment requires --align-faces")
    if args.screen_descent and not (args.fit_top and args.tabletop_clearance):
        parser.error("--screen-descent requires --fit-top and --tabletop-clearance")
    if args.sweep_support_clearance and not (args.mesh_descent and args.tabletop_clearance):
        parser.error("--sweep-support-clearance requires mesh descent screening and tabletop clearance")
    if args.settle_grasp_wrist and not (args.sweep_support_clearance and args.measured_closure):
        parser.error("--settle-grasp-wrist requires sweep support clearance and measured closure")
    if args.detour_descent and not args.screen_descent:
        parser.error("--detour-descent requires --screen-descent")
    if args.mesh_descent and not args.screen_descent:
        parser.error("--mesh-descent requires --screen-descent")
    if args.registered_sweep and not (args.mesh_descent and args.register_approach):
        parser.error("--registered-sweep requires --mesh-descent and --register-approach")
    if args.screen_grasp_endpoint and not (args.mesh_descent and args.choose_wrist):
        parser.error("--screen-grasp-endpoint requires --mesh-descent and --choose-wrist")
    if args.route_grasp and not args.screen_grasp_endpoint:
        parser.error("--route-grasp requires --screen-grasp-endpoint")
    if args.rank_closure and not args.screen_grasp_endpoint:
        parser.error("--rank-closure requires --screen-grasp-endpoint")
    if args.stabilize_grasp_choice and not args.rank_closure:
        parser.error("--stabilize-grasp-choice requires --rank-closure")
    if args.opposed_closure and not args.rank_closure:
        parser.error("--opposed-closure requires --rank-closure")
    if args.measured_closure and not (args.opposed_closure and args.stabilize_grasp_choice):
        parser.error("--measured-closure requires --opposed-closure and --stabilize-grasp-choice")
    if not np.isfinite(args.settle_filter_seconds) or args.settle_filter_seconds < 0.:
        parser.error("--settle-filter-seconds must be finite and nonnegative")
    if args.preserve_lift_wrist and not args.encoder_lift:
        parser.error("--preserve-lift-wrist requires --encoder-lift")
    if not 0. <= args.closure_proxy_margin <= .003:
        parser.error("--closure-proxy-margin must be between 0 and 0.003 m")
    if args.lower_grasp_candidates and not args.opposed_closure:
        parser.error("--lower-grasp-candidates requires --opposed-closure")
    if args.center_contacts and not args.opposed_closure:
        parser.error("--center-contacts requires --opposed-closure")
    if args.two_finger_target and not (args.opposed_closure and args.fingertip_target):
        parser.error("--two-finger-target requires --opposed-closure and --fingertip-target")
    if not .35 <= args.closure_ramp <= 1.30:
        parser.error("--closure-ramp must be in [.35, 1.30] seconds")
    if args.latch_pinch and not (args.opposed_closure and args.grip_gate):
        parser.error("--latch-pinch requires --opposed-closure and --grip-gate")
    if not 0. <= args.pinch_preload <= .25 or (args.pinch_preload and not args.latch_pinch):
        parser.error("--pinch-preload must be between 0 and 0.25 rad and requires --latch-pinch")
    if not 0. <= args.held_center_prior_weight <= 1.:
        parser.error("--held-center-prior-weight must be in [0, 1]")
    if args.fit_held and not args.visual_place:
        parser.error("--fit-held requires --visual-place")
    if args.pinch_place and not args.visual_place:
        parser.error("--pinch-place requires --visual-place")
    if args.fit_marker and not args.visual_place:
        parser.error("--fit-marker requires --visual-place")
    if args.fit_held_face and not args.visual_place:
        parser.error("--fit-held-face requires --visual-place")
    if args.inspect_held and not args.visual_place:
        parser.error("--inspect-held requires --visual-place")
    if args.register_held and not args.visual_place:
        parser.error("--register-held requires --visual-place")
    if args.register_approach and not args.fit_top:
        parser.error("--register-approach requires --fit-top")
    if args.register_tilt and not args.register_held:
        parser.error("--register-tilt requires --register-held")
    if args.footprint_release and not (args.fit_marker and args.register_tilt and args.corner_descent):
        parser.error("--footprint-release requires --fit-marker, --register-tilt, and --corner-descent")
    if args.footprint_window and not args.footprint_release:
        parser.error("--footprint-window requires --footprint-release")
    if args.steady_footprint and not (args.footprint_release and args.smooth_place and args.staged_place):
        parser.error("--steady-footprint requires --footprint-release, --smooth-place, and --staged-place")
    if args.align_placement_yaw and not args.footprint_release:
        parser.error("--align-placement-yaw requires --footprint-release")
    if args.yaw_near_marker and not args.align_placement_yaw:
        parser.error("--yaw-near-marker requires --align-placement-yaw")
    if args.footprint_yaw and not args.align_placement_yaw:
        parser.error("--footprint-yaw requires --align-placement-yaw")
    if not .1 <= args.placement_yaw_limit <= .55 or (
            args.placement_yaw_limit != .25 and not args.align_placement_yaw):
        parser.error("--placement-yaw-limit requires --align-placement-yaw and must be in [.1, .55] rad")
    if not 2. <= args.place_seconds <= 8.:
        parser.error("--place-seconds must be in [2, 8]")
    if not 0. <= args.descent_grace <= 3. or (args.descent_grace and not args.staged_place):
        parser.error("--descent-grace requires --staged-place and must be in [0, 3] seconds")
    if args.level_held and not (args.staged_place and args.fit_marker
                                and args.register_held and args.register_tilt):
        parser.error("--level-held requires --staged-place, --fit-marker, --register-held, and --register-tilt")
    if args.guard_descent and not args.footprint_release:
        parser.error("--guard-descent requires --footprint-release")
    if args.retreat_descent and not (args.guard_descent and args.hold_transfer_height and args.smooth_place):
        parser.error("--retreat-descent requires --guard-descent, --hold-transfer-height, and --smooth-place")
    if args.staged_place and not args.visual_place:
        parser.error("--staged-place requires --visual-place")
    if not .5 <= args.place_gain <= 2.:
        parser.error("--place-gain must be in [.5, 2]")
    if not 1. <= args.descent_gain <= 3. or (args.descent_gain != 1. and not args.staged_place):
        parser.error("--descent-gain must be in [1, 3] and requires staged placement")
    if args.hold_release_confirmation and not (args.footprint_release and args.corner_descent):
        parser.error("--hold-release-confirmation requires footprint and corner descent checks")
    if not 0. < args.near_surface_step <= .004:
        parser.error("--near-surface-step must be above zero and at most .004 m")
    if not .035 <= args.slow_descent_gap <= .08:
        parser.error("--slow-descent-gap must be in [.035, .08] m")
    if not 0. < args.descent_orientation_weight <= .04:
        parser.error("--descent-orientation-weight must be above zero and at most .04")
    if args.center_rotation_compensation and not (args.visual_place and args.register_held):
        parser.error("--center-rotation-compensation requires visual held registration")
    if args.level_before_descent and not args.level_held:
        parser.error("--level-before-descent requires --level-held")
    if args.scale_descent_speed and not (args.corner_descent and args.smooth_place):
        parser.error("--scale-descent-speed requires corner descent and smooth placement")
    if args.anchor_descent_xy and not (args.steady_footprint and args.smooth_place):
        parser.error("--anchor-descent-xy requires steady footprint and smooth placement")
    if args.preserve_descent_wrist and not args.staged_place:
        parser.error("--preserve-descent-wrist requires staged placement")
    if not .07 <= args.encoder_lift_height <= .16 or (
            args.encoder_lift_height != .12 and not args.encoder_lift):
        parser.error("--encoder-lift-height must be in [.07, .16] m and requires --encoder-lift")
    if not 0. <= args.hover_raise_deadband <= .025 or (
            args.hover_raise_deadband and args.placement_hover_gap - args.hover_raise_deadband < .035):
        parser.error("--hover-raise-deadband must leave at least .035 m of hover clearance")
    if args.level_placement_geometry and not args.footprint_release:
        parser.error("--level-placement-geometry requires footprint placement")
    if not 0. <= args.match_contact_height <= .045 or (
            args.match_contact_height and not args.opposed_closure):
        parser.error("--match-contact-height must be in [0, .045] and requires --opposed-closure")
    if args.registered_sweep_fallback and not (args.register_approach and args.screen_descent):
        parser.error("--registered-sweep-fallback requires approach registration and descent screening")
    if args.reverse_occluded_reach and not args.screen_descent:
        parser.error("--reverse-occluded-reach requires descent screening")
    if args.reach_visibility_score and not args.screen_grasp_endpoint:
        parser.error("--reach-visibility-score requires grasp endpoint screening")
    if args.fit_marker_in_floor_frame and not (args.fit_marker and args.level_placement_geometry):
        parser.error("--fit-marker-in-floor-frame requires marker fitting and leveled placement geometry")
    if args.require_square_marker and not args.fit_marker:
        parser.error("--require-square-marker requires --fit-marker")
    if args.raise_for_marker_fit and not (args.require_square_marker and args.staged_place):
        parser.error("--raise-for-marker-fit requires square-marker fitting and staged placement")
    if args.dominant_marker_plane and not args.fit_marker:
        parser.error("--dominant-marker-plane requires --fit-marker")
    if args.centered_footprint_yaw and not args.footprint_yaw:
        parser.error("--centered-footprint-yaw requires --footprint-yaw")
    if not 0. <= args.tilt_for_footprint <= .065 or (
            args.tilt_for_footprint and not (args.footprint_release and args.staged_place)):
        parser.error("--tilt-for-footprint must be in [0, .065] rad and requires staged footprint placement")
    if not 0. < args.placement_smoothing_gain <= 1.:
        parser.error("--placement-smoothing-gain must be in (0, 1]")
    if args.direct_aligned_descent and not args.scale_descent_speed:
        parser.error("--direct-aligned-descent requires guarded descent speed scaling")
    if args.prioritize_footprint_axis and not args.footprint_release:
        parser.error("--prioritize-footprint-axis requires footprint placement")
    if not 0. <= args.slip_preload <= .10 or (
            args.slip_preload and not (args.visual_place and args.register_held) or
            args.slip_preload and args.latch_pinch):
        parser.error("--slip-preload requires visual held registration and an unlatched grip")
    if not 0. <= args.placement_hover_gap <= .10 or (
            args.placement_hover_gap and not (args.staged_place and args.register_held and args.fit_marker)):
        parser.error("--placement-hover-gap needs a gap in [0, .10] m and staged visual registration")
    if args.hold_transfer_height and not args.staged_place:
        parser.error("--hold-transfer-height requires --staged-place")
    if args.corner_descent and not (args.staged_place and args.register_tilt):
        parser.error("--corner-descent requires --staged-place and --register-tilt")
    if args.retry_alignment and not (args.corner_descent and args.hold_transfer_height):
        parser.error("--retry-alignment requires --corner-descent and --hold-transfer-height")
    if args.smooth_place and not args.visual_place:
        parser.error("--smooth-place requires --visual-place")
    if not -.25 <= args.transfer_yaw <= .25 or (args.transfer_yaw and not args.visual_place):
        parser.error("--transfer-yaw requires --visual-place and must be within ±.25 rad")
    if not 0 < args.reach_increment <= .06:
        parser.error("--reach-increment must be in (0, .06] radians per update")
    result = run(args.output, args.palm_yaw_deg, args.wrist_standoff_m,
                 args.fingertip_target, args.high_resolution, args.tabletop_clearance, args.reach_increment,
                 args.arm_gain, args.preclosure, args.fit_top, args.partial_face, args.encoder_lift,
                 args.thumb_delay, args.lift_ramp, args.align_faces, args.slew_alignment,
                 args.screen_descent, args.detour_descent, args.case, args.reveal_marker,
                 args.thumb_base, args.grasp_pitch, args.middle_curl, args.visual_place,
                 args.fit_held, args.pinch_place, args.fit_marker, args.fit_held_face,
                 args.inspect_held, args.register_held, args.register_tilt, args.staged_place,
                 args.grip_gate, args.place_gain, args.hold_transfer_height,
                 args.corner_descent, args.retry_alignment, args.smooth_place, args.transfer_yaw,
                 args.index_curl, args.grasp_shift_y, args.register_approach, args.choose_wrist,
                 args.footprint_release, args.footprint_window, args.steady_footprint,
                 args.descent_votes, args.align_placement_yaw, args.place_seconds,
                 args.descent_grace, level_held=args.level_held, guard_descent=args.guard_descent,
                 retreat_descent=args.retreat_descent, isolate_support=args.isolate_support,
                 transfer_index_relief=args.transfer_index_relief, yaw_near_marker=args.yaw_near_marker,
                 recover_index_support=args.recover_index_support,
                 footprint_yaw=args.footprint_yaw, placement_yaw_limit=args.placement_yaw_limit,
                 free_standing=args.free_standing, stance_feedback=args.stance_feedback,
                 approach_lift=args.approach_lift, mesh_descent=args.mesh_descent,
                 screen_grasp_endpoint=args.screen_grasp_endpoint, route_grasp=args.route_grasp,
                 rank_closure=args.rank_closure, stabilize_grasp_choice=args.stabilize_grasp_choice,
                 opposed_closure=args.opposed_closure, center_contacts=args.center_contacts,
                 measured_closure=args.measured_closure, settle_filter_seconds=args.settle_filter_seconds,
                 preserve_lift_wrist=args.preserve_lift_wrist,
                 closure_proxy_margin=args.closure_proxy_margin,
                 lower_grasp_candidates=args.lower_grasp_candidates,
                 closure_ramp=args.closure_ramp,
                 latch_pinch=args.latch_pinch, pinch_preload=args.pinch_preload,
                 two_finger_target=args.two_finger_target, placement_hover_gap=args.placement_hover_gap,
                 descent_gain=args.descent_gain,
                 fast_place_observation=args.fast_place_observation,
                 hold_release_confirmation=args.hold_release_confirmation,
                 sweep_support_clearance=args.sweep_support_clearance,
                 settle_grasp_wrist=args.settle_grasp_wrist,
                 near_surface_step=args.near_surface_step, slow_descent_gap=args.slow_descent_gap,
                 held_center_prior_weight=args.held_center_prior_weight,
                 descent_orientation_weight=args.descent_orientation_weight,
                 center_rotation_compensation=args.center_rotation_compensation,
                 level_before_descent=args.level_before_descent,
                 scale_descent_speed=args.scale_descent_speed,
                 anchor_descent_xy=args.anchor_descent_xy,
                 preserve_descent_wrist=args.preserve_descent_wrist,
                 encoder_lift_height=args.encoder_lift_height,
                 hover_raise_deadband=args.hover_raise_deadband,
                 level_placement_geometry=args.level_placement_geometry,
                 match_contact_height=args.match_contact_height,
                 registered_sweep_fallback=args.registered_sweep_fallback,
                 reverse_occluded_reach=args.reverse_occluded_reach,
                 reach_visibility_score=args.reach_visibility_score,
                 fit_marker_in_floor_frame=args.fit_marker_in_floor_frame,
                 require_square_marker=args.require_square_marker,
                 raise_for_marker_fit=args.raise_for_marker_fit,
                 dominant_marker_plane=args.dominant_marker_plane,
                 centered_footprint_yaw=args.centered_footprint_yaw,
                 tilt_for_footprint=args.tilt_for_footprint,
                 placement_smoothing_gain=args.placement_smoothing_gain,
                 direct_aligned_descent=args.direct_aligned_descent,
                 prioritize_footprint_axis=args.prioritize_footprint_axis,
                 slip_preload=args.slip_preload,
                 registered_sweep=args.registered_sweep)
    print(json.dumps(result))
    sys.exit(not (result["success"] or result["hidden_object_control_passed"]))
