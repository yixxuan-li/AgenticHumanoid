"""Exercise one onboard navigation decision through the physical G1 gait policy."""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import nnls
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.perception.head_mount import add_dex3_head_camera
from humanoid_skill_lab.perception.onboard_camera import OnboardCamera
from humanoid_skill_lab.skills.onboard_navigation import decide_step, estimate_floor
from scene_reconstruction.scalebfm import RobotState, ScaleBFM, build_robot_scene


def run(output, blocked, full_body_stand=False, joint_hold=False, balance_hold=False,
        calibrated_start=False, support_hold=False, walk_speed=.30, planning_ticks=20,
        ramp_ticks=0, recover_support=False, land_swing=False, brake_support=False,
        foot_reference=False, yaw_limit=.55, tilt_limit=0., lateral_goal=False, slow_radius=0.,
        range_brake=False, approach_support=False, visual_yaw_rate=False, gait_ankle_gain=0.,
        anchor_feet=False, measured_stance=False, support_gate=False, stride_m=.10,
        brake_foot=False, floor_landing=False, braking_deceleration=.5, gait_support_blend=0.,
        additive_gait_support=False, swing_period_ticks=24, adaptive_swing_period=False,
        stop_before_arrival=False, visual_support_brake=False, anchored_swing_clearance=.045,
        finish_swing_before_brake=False, anchored_stance_width=.21, lateral_balance_step=False,
        predict_lateral_lean=False, stance_guided_pelvis=False, dense_floor_recovery=False,
        floor_update_ticks=4, floor_attitude_gain=1., pelvis_range_brake=False,
        scale_swing_clearance=False, approach_gait_floor=.15, brake_damping=1.7,
        brake_acceleration_limit=.8, brake_resume_rate=.12, final_approach_scale=1.,
        brake_center_gain=3., recovery_blend_ticks=25, kinematic_support_brake=False,
        recovery_ankle_balance=False, recovery_ankle_gain=1., visual_support_brake_gain=1.,
        creep_progress=False, creep_stride_floor=.60, turn_swing_extension=0., stance_shift_phase_exponent=1.,
        preferred_turn_limit_rad=None, tilt_gait_scale=False, instant_range_brake=False,
        smooth_recovery_blend=False, recovery_ankle_rate_gain=0., capture_brake_foot=False,
        capture_lateral=False, visual_brake_arrival_only=False, creep_speed_limit=.10,
        arrival_pelvis_shift=False, approach_radius_m=.30):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    swing_period = .02 * swing_period_ticks
    accumulated_swing_phase = 0.
    source = ROOT / "vendor/ScaleBFM"
    asset = source / "ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof.xml"
    policy = ScaleBFM(source, ROOT / "checkpoints/scalebfm_m.pt",
                      ROOT / "checkpoints/scalebfm_m_metadata.json", asset, output)
    calibration = mujoco.MjSpec.from_file(str(asset))
    calibration.delete(calibration.geom("floor"))
    add_dex3_head_camera(calibration)
    robot = calibration.compile()
    layout = output / "layout.xml"
    goal_xy = np.array([1.05, .32 if lateral_goal else 0.])
    wall = '<geom name="wall" type="box" pos=".52 0 .18" size=".03 .45 .18"/>' if blocked else ""
    layout.write_text(f'''<mujoco><worldbody>
        <geom name="floor" type="plane" size="3 3 .05" rgba=".3 .3 .3 1"/>
        <geom name="goal" type="box" pos="{goal_xy[0]} {goal_xy[1]} .005" size=".065 .065 .005"
              rgba=".02 .85 .06 1" contype="0" conaffinity="0"/>{wall}
        </worldbody></mujoco>''')
    model = build_robot_scene(asset, layout, output / "scene.xml", head_camera=True)
    data = mujoco.MjData(model)
    encoder = RobotState(model, policy.metadata)
    standing_height = .76
    standing_attitude = Rotation.identity()
    nominal = np.array(policy.metadata["default_dof_pos"])
    if (full_body_stand or joint_hold or balance_hold) and not calibrated_start:
        motion = source / "ScaleBridge/scalebridge/data/motion/g1_29dof/squat.npz"
        with np.load(motion) as clip:
            nominal = clip["joint_pos"][0].copy()
            standing_height = float(clip["body_pos_w"][0, 0, 2])
            recorded = Rotation.from_quat(clip["body_quat_w"][0, 0], scalar_first=True)
            standing_attitude = Rotation.from_euler("z", -recorded.as_euler("xyz")[2]) * recorded
    data.qpos[:7] = [0, 0, standing_height, *standing_attitude.as_quat(scalar_first=True)]
    data.qpos[encoder.qadr] = nominal
    mujoco.mj_forward(model, data)
    # Static neutral body geometry is derived from the calibrated robot only.
    neutral = mujoco.MjData(robot)
    robot_encoder = RobotState(robot, policy.metadata)
    neutral.qpos[:7] = [0, 0, 0, *standing_attitude.as_quat(scalar_first=True)]
    neutral.qpos[robot_encoder.qadr] = nominal
    mujoco.mj_kinematics(robot, neutral)
    foot_bodies = [robot.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    soles = np.isin(robot.geom_bodyid, foot_bodies) & (robot.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
    if calibrated_start:
        standing_height = float(np.max(robot.geom_size[soles, 0] - neutral.geom_xpos[soles, 2])) + .002
        data.qpos[2] = standing_height
        mujoco.mj_forward(model, data)
    body_xyz = neutral.xpos[robot_encoder.selected_bodies].copy()
    body_quat = neutral.xquat[robot_encoder.selected_bodies].copy()
    names = policy.metadata["joint_names"]
    offsets = np.asarray(policy.metadata["future_idx"]) * .02
    previous = nominal
    previous_servo = nominal
    stiffness = np.asarray(policy.metadata["stiffness"])
    damping = np.asarray(policy.metadata["damping"])
    limits = np.asarray(policy.metadata["torque_limit"])
    pitch_joints = [policy.metadata["joint_names"].index(f"{side}_ankle_pitch_joint")
                    for side in ("left", "right")]
    roll_joints = [policy.metadata["joint_names"].index(f"{side}_ankle_roll_joint")
                   for side in ("left", "right")]
    compensation = np.zeros(robot.nv)
    jacobian = np.zeros((3, robot.nv))
    sole_ids = np.flatnonzero(soles)
    leg_columns = [np.array([i for i, name in enumerate(policy.metadata["joint_names"])
                             if name.startswith((f"{side}_hip", f"{side}_knee", f"{side}_ankle"))])
                   for side in ("left", "right")]
    pelvis = robot.body("pelvis").id
    weight = float(robot.body_mass.sum() * -robot.opt.gravity[2])
    decisions = []
    first_rejection = None
    fall = False
    wall_contacts = 0
    gait_trace = []
    arrival_radius = .30
    required_stop_time = .50
    min_goal_distance = float(np.linalg.norm(goal_xy - data.qpos[:2]))
    arrival_entry_speed = None
    settled_time = 0.
    longest_settled_time = 0.
    wall_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "env_wall")
    command = None
    step_count = 0
    slow_ticks = 0
    previous_range = None
    previous_bearing = None
    yaw_rate = 0.
    peak_visual_yaw_rate = 0.
    range_rate = 0.
    instant_range_rate = 0.
    braking_pause = False
    braking_pause_ticks = 0
    brake_wait_ticks = 0
    brake_wait_run = 0
    peak_approach_speed = 0.
    approach_support_ticks = 0
    stance_overrides = 0
    consecutive_step_ticks = 0
    swing_ticks = 0
    support_wait_ticks = 0
    recovery_pose = None
    kinematic_brake_substeps = 0
    recovery_balance_ticks = 0
    recovery_rate_ticks = 0
    creep_progress_ticks = 0
    recovery_tick = 0
    landing_ticks = 0
    recovery_heights = []
    previous_sole_offsets = {}
    com_velocity = np.zeros(2)
    peak_brake_acceleration = 0.
    foot_references = [policy.metadata["selected_body_names"].index(f"{side}_ankle_roll_link")
                       for side in ("left", "right")]
    pelvis_reference = policy.metadata["selected_body_names"].index("pelvis")
    swing_side = 0
    floor_updates = 0
    floor_rate_decay = .65 ** (floor_update_ticks / 4.)
    # Keep the same filter time constants when the planning interval changes.
    yaw_rate_decay = .65 ** (planning_ticks / 8.)
    range_rate_decay = .45 ** (planning_ticks / 8.)
    floor_failure = None
    attitude = Rotation.identity()
    angular_rate = np.zeros(3)
    base_height = standing_height
    recovery_floor_only = False
    dense_floor_recoveries = 0
    support_unobserved_substeps = 0
    dual_landing_ticks = 0
    with_camera = OnboardCamera(model, camera_name="head_rgbd", joint_names=names)
    try:
        for tick in range(250):
            if tick % floor_update_ticks == 0:
                observation = with_camera.observe(data, "onboard_vision")
                floor_details = {}
                estimate = estimate_floor(robot, "head_rgbd", names, observation, floor_details)
                recovery_floor_only = False
                if estimate is None and dense_floor_recovery:
                    dense_details = {}
                    estimate = estimate_floor(robot, "head_rgbd", names, observation, dense_details, sample_stride=2)
                    if estimate is None:
                        full_details = {}
                        estimate = estimate_floor(robot, "head_rgbd", names, observation, full_details, sample_stride=1)
                        floor_details["full_depth_retry"] = full_details
                    recovery_floor_only = estimate is not None
                    dense_floor_recoveries += int(recovery_floor_only)
                    floor_details["dense_retry"] = dense_details
                if estimate is None:
                    command = None
                    floor_failure = {"tick": tick, **floor_details}
                    np.savez_compressed(output / "floor_failure_rgbd.npz", rgb=observation.rgb,
                                        depth=observation.depth, intrinsics=observation.intrinsics,
                                        joints=observation.proprioception["joint_position"])
                    break
                up, base_height = estimate
                axis = np.cross(up, [0., 0., 1.])
                norm = np.linalg.norm(axis)
                corrected = (Rotation.from_rotvec(axis / norm * np.arctan2(norm, up[2]))
                             if norm > 1e-8 else Rotation.identity())
                if floor_updates:
                    attitude_change = (attitude.inv() * corrected).as_rotvec()
                    if floor_attitude_gain != 1.:
                        attitude_change *= floor_attitude_gain
                        corrected = attitude * Rotation.from_rotvec(attitude_change)
                    measured_rate = attitude_change / (.02 * floor_update_ticks)
                    angular_rate = floor_rate_decay * angular_rate + (1. - floor_rate_decay) * np.clip(
                        measured_rate, -4., 4.)
                attitude = corrected
                floor_updates += 1
            if tick % planning_ticks == 0 and tick % floor_update_ticks != 0:
                observation = with_camera.observe(data, "onboard_vision")
            if tick % planning_ticks == 0:
                pixels = [] if first_rejection is None else None
                command = decide_step(robot, "head_rgbd", names, observation, obstacle_pixels=pixels,
                                      preferred_turn_limit_rad=preferred_turn_limit_rad,
                                      approach_radius_m=approach_radius_m)
                decisions.append(command.status)
                if visual_yaw_rate and command.goal_bearing_rad is not None and command.goal_range_m > .40:
                    bearing = command.goal_bearing_rad
                    if previous_bearing is not None:
                        previous_time, previous_angle = previous_bearing
                        difference = (previous_angle - bearing + np.pi) % (2. * np.pi) - np.pi
                        raw = difference / (observation.timestamp - previous_time)
                        yaw_rate = (yaw_rate_decay * yaw_rate
                                    + (1. - yaw_rate_decay) * float(np.clip(raw, -2., 2.)))
                        peak_visual_yaw_rate = max(peak_visual_yaw_rate, abs(yaw_rate))
                    previous_bearing = (observation.timestamp, bearing)
                elif visual_yaw_rate:
                    previous_bearing = None
                    yaw_rate *= yaw_rate_decay
                if range_brake and command.goal_range_m is not None:
                    if previous_range is not None:
                        previous_time, previous_distance = previous_range
                        raw_speed = (previous_distance - command.goal_range_m) / (observation.timestamp - previous_time)
                        instant_range_rate = float(np.clip(raw_speed, -1.2, 1.2))
                        range_rate = (range_rate_decay * range_rate
                                      + (1. - range_rate_decay) * float(np.clip(raw_speed, -.8, .8)))
                        peak_approach_speed = max(peak_approach_speed, range_rate)
                    previous_range = (observation.timestamp, command.goal_range_m)
                elif range_brake:
                    previous_range = None
                    range_rate = 0.
                    instant_range_rate = 0.
                if first_rejection is None and command.status == "no_observed_clearance":
                    first_rejection = {"tick": tick, "headings": command.blocked_headings}
                    with_camera.renderer.enable_segmentation_rendering()
                    try:
                        labels = with_camera.renderer.render()
                    finally:
                        with_camera.renderer.disable_segmentation_rendering()
                    sources = []
                    for heading_pixels in pixels:
                        samples = labels[heading_pixels[:, 0], heading_pixels[:, 1]]
                        geom_ids = samples[samples[:, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), 0]
                        bodies, counts = np.unique(model.geom_bodyid[geom_ids], return_counts=True)
                        sources.append({model.body(int(body)).name: int(count)
                                        for body, count in zip(bodies, counts, strict=True)})
                    first_rejection["evaluation_only_sources"] = sources
                    np.savez_compressed(output / "first_rejection_rgbd.npz", rgb=observation.rgb,
                                        depth=observation.depth, intrinsics=observation.intrinsics,
                                        joints=observation.proprioception["joint_position"])
            if recovery_floor_only:
                # Recovery frames can stabilize the body. Resume stepping
                # only after a fresh navigation clearance check.
                command = None
            tilt_ok = not tilt_limit or attitude.magnitude() <= tilt_limit
            q = data.qpos[encoder.qadr].copy()
            velocity = (q - previous) / .02
            previous = q
            neutral.qpos[3:7] = [1., 0., 0., 0.]
            neutral.qpos[robot_encoder.qadr] = q
            mujoco.mj_kinematics(robot, neutral)
            ankle_xyz = neutral.xpos[foot_bodies].copy()
            measured_ankles = attitude.apply(ankle_xyz)
            clearances = (attitude.apply(neutral.geom_xpos[sole_ids])[:, 2]
                          + base_height - robot.geom_size[sole_ids, 0])
            support_clearances = [
                float(np.min(np.abs(clearances[robot.geom_bodyid[sole_ids] == foot])))
                for foot in foot_bodies
            ]
            feet_near_floor = all(clearance <= .020 for clearance in support_clearances)
            nearest_sole = int(np.argmin(abs(clearances)))
            stance_velocity = None
            if abs(clearances[nearest_sole]) <= .020:
                # A stationary sole constrains base velocity. Estimate it
                # from encoder rates and camera-derived body angular rate.
                body_rate = angular_rate.copy()
                if visual_yaw_rate:
                    body_rate[2] = yaw_rate
                support = (sole_ids[abs(clearances) <= .020] if kinematic_support_brake
                           else sole_ids[[nearest_sole]])
                up_in_base = attitude.inv().apply([0., 0., 1.])
                estimates = []
                mujoco.mj_comPos(robot, neutral)
                for geom in support:
                    point = neutral.geom_xpos[geom]
                    if kinematic_support_brake:
                        # A rolling sole is fixed at its floor-facing surface,
                        # while the collision sphere's center can move.
                        point = point - robot.geom_size[geom, 0] * up_in_base
                    mujoco.mj_jac(robot, neutral, jacobian, None, point, int(robot.geom_bodyid[geom]))
                    relative_velocity = jacobian[:, robot_encoder.vadr] @ velocity
                    estimates.append(-attitude.apply(relative_velocity + np.cross(body_rate, point))[:2])
                stance_velocity = np.median(estimates, axis=0)
            stopping_room = None
            closing_rate = max(range_rate, instant_range_rate) if instant_range_brake else range_rate
            if range_brake and command and command.goal_range_m is not None:
                stopping_distance = max(closing_rate, 0.) ** 2 / (2. * braking_deceleration)
                stopping_room = command.goal_range_m - approach_radius_m - stopping_distance
            if stop_before_arrival:
                braking_pause = bool(stopping_room is not None and (
                    (braking_pause and range_rate > brake_resume_rate)
                    or (stopping_room <= 0. and closing_rate >= .20)))
                braking_pause_ticks += int(braking_pause)
            finish_swing = (finish_swing_before_brake and braking_pause and consecutive_step_ticks
                            and not feet_near_floor and brake_wait_run < 8
                            and command.status == "step" and tilt_ok)
            brake_wait_run = brake_wait_run + 1 if finish_swing else 0
            brake_wait_ticks += int(bool(finish_swing))
            if command and command.status == "step" and tilt_ok and (not braking_pause or finish_swing):
                yaw = command.turn_rad
                slowdown = (float(np.clip((command.goal_range_m - approach_radius_m)
                                          / (slow_radius - approach_radius_m), .20, 1.))
                            if slow_radius else 1.)
                if range_brake:
                    # Reserve distance to stop at a conservative assumed
                    # deceleration from the onboard closing-speed estimate.
                    slowdown = min(slowdown, float(np.clip(stopping_room / .40, .12, 1.)))
                if (creep_progress and feet_near_floor and stopping_room > 0.
                        and abs(range_rate) < creep_speed_limit and command.goal_range_m < .55):
                    # Support a short stride when the observed target range
                    # has stalled. The floor vanishes at the arrival boundary.
                    near_stop = [approach_radius_m, approach_radius_m + .06]
                    minimum_scale = float(np.interp(command.goal_range_m, near_stop, [0., creep_stride_floor]))
                    creep_progress_ticks += int(minimum_scale > slowdown)
                    slowdown = max(slowdown, minimum_scale)
                if tilt_gait_scale:
                    slowdown *= float(np.interp(attitude.magnitude(), [.10, .28], [1., .45]))
                approach_blend = (float(np.clip(stopping_room / .35, approach_gait_floor, 1.))
                                  if approach_support else 1.)
                approach_support_ticks += int(approach_blend < 1.)
                slow_ticks += int(slowdown < 1.)
                distance = np.minimum(command.forward_m, (.18 + offsets) * walk_speed * slowdown)
                # Ease into the final approach as the observed range falls.
                # A hard threshold can alternate between gait amplitudes.
                final_scale = float(np.interp(command.goal_range_m, [approach_radius_m, approach_radius_m + .20],
                                              [final_approach_scale, 1.]))
                distance *= final_scale
                step_count += 1
                consecutive_step_ticks += 1
            else:
                yaw, distance = 0., np.zeros_like(offsets)
                slowdown = 1.
                approach_blend = 1.
                if recover_support and consecutive_step_ticks:
                    if consecutive_step_ticks >= 16:
                        swing_side = 1 - swing_side
                    recovery_pose = q.copy()
                    recovery_tick = tick
                    previous_sole_offsets = {}
                    com_velocity[:] = 0.
                consecutive_step_ticks = 0
                swing_ticks = 0
            bounded_yaw = float(np.clip(yaw, -yaw_limit, yaw_limit))
            turn = Rotation.from_euler("z", bounded_yaw)
            positions = np.tile(turn.apply(body_xyz), (len(offsets), 1, 1))
            positions[:, :, :2] += distance[:, None, None] * np.array([np.cos(yaw), np.sin(yaw)])
            waiting_for_support = False
            brake_foot_offset = 0.
            capture_lateral_offset = 0.
            capture_window_active = False
            lateral_balance_offset = 0.
            pelvis_brake_offset = 0.
            gait_period = swing_period
            if foot_reference and consecutive_step_ticks:
                phase_ticks = consecutive_step_ticks
                if support_gate:
                    # Use floor-relative sole height and the calibrated mass
                    # model to transfer weight before each commanded swing.
                    stance = 1 - (swing_side + swing_ticks // swing_period_ticks) % 2
                    mujoco.mj_comPos(robot, neutral)
                    com = attitude.apply(neutral.subtree_com[pelvis])
                    stance_soles = sole_ids[robot.geom_bodyid[sole_ids] == foot_bodies[stance]]
                    sole_centers = attitude.apply(neutral.geom_xpos[stance_soles])
                    stance_height = np.min(sole_centers[:, 2] - robot.geom_size[stance_soles, 0]) + base_height
                    toward_support = sole_centers[:, :2].mean(axis=0) - com[:2]
                    lateral = np.array([-np.sin(yaw), np.cos(yaw)])
                    waiting_for_support = swing_ticks % swing_period_ticks == 0 and bool(
                        stance_height > .025 or abs(toward_support @ lateral) > .06)
                    phase_ticks = swing_ticks
                    swing_ticks += int(not waiting_for_support)
                    support_wait_ticks += int(waiting_for_support)
                if adaptive_swing_period or turn_swing_extension:
                    # Keep the phase continuous when the observed turn changes.
                    if turn_swing_extension:
                        gait_period += turn_swing_extension * min(1., abs(bounded_yaw) / .25)
                    else:
                        gait_period = float(np.interp(abs(yaw), [0., .35], [.64, .40]))
                    accumulated_swing_phase += .02 / gait_period
                    cycle = accumulated_swing_phase
                else:
                    cycle = phase_ticks * .02 / gait_period
                phase = np.clip(cycle % 1. + offsets / gait_period, 0., 1.)
                active_swing = (swing_side + int(cycle)) % 2
                if measured_stance:
                    measured_soles = attitude.apply(neutral.geom_xpos[sole_ids])[:, 2] - robot.geom_size[sole_ids, 0]
                    sole_heights = [measured_soles[robot.geom_bodyid[sole_ids] == body].min()
                                    for body in foot_bodies]
                    if abs(sole_heights[0] - sole_heights[1]) > .025:
                        inferred_swing = int(np.argmax(sole_heights))
                        stance_overrides += int(active_swing != inferred_swing)
                        active_swing = inferred_swing
                travel = min(command.forward_m, stride_m * slowdown) * final_scale
                progression = phase * phase * (3. - 2. * phase)
                direction = np.array([np.cos(yaw), np.sin(yaw)])
                if pelvis_range_brake and stopping_room is not None:
                    pressure = float(np.clip((.25 - stopping_room) / .25, 0., 1.))
                    pelvis_brake_offset = min(.07, .10 * max(range_rate, 0.)) * pressure
                    positions[:, pelvis_reference, :2] -= pelvis_brake_offset * direction
                positions[:, foot_references, :2] -= distance[:, None, None] * direction
                positions[:, foot_references[active_swing], :2] += (travel * progression)[:, None] * direction
                positions[:, foot_references[active_swing], 2] += .055 * np.sin(np.pi * phase)
                if stance_guided_pelvis:
                    lateral = np.array([-direction[1], direction[0]])
                    mujoco.mj_comPos(robot, neutral)
                    com = attitude.apply(neutral.subtree_com[pelvis])
                    toward_stance = measured_ankles[1 - active_swing, :2] - com[:2]
                    lateral_shift = float(np.clip(toward_stance @ lateral, -.055, .055))
                    # Move weight toward the stance foot earlier during swing.
                    shift_profile = np.sin(np.pi * phase ** stance_shift_phase_exponent)
                    positions[:, pelvis_reference, :2] += (
                        lateral_shift * shift_profile[:, None] * lateral)
                else:
                    positions[:, pelvis_reference, 1] += (-1 if active_swing == 0 else 1) * .035 * np.sin(np.pi * phase)
                if anchor_feet:
                    stance = 1 - active_swing
                    # Work in the leveled base frame. Measured stance feet
                    # do not acquire fictitious forward motion from the command.
                    positions[:, foot_references[stance], :] = measured_ankles[stance]
                    landing = measured_ankles[stance].copy()
                    landing[:2] += travel * direction
                    lateral = np.array([-direction[1], direction[0]])
                    landing[:2] += (-1 if active_swing == 1 else 1) * anchored_stance_width * lateral
                    if brake_foot and slowdown < 1.:
                        # Put the landing ahead of the moving base to oppose
                        # forward momentum, within the current cleared distance.
                        front = float(landing[:2] @ direction)
                        braking_front = min(command.forward_m, .16 * max(range_rate, 0.), .10)
                        brake_foot_offset = float(np.clip(braking_front - front, 0., .08))
                        landing[:2] += brake_foot_offset * direction
                    capture_window_m = .60
                    capture_window_active = capture_brake_foot and (finish_swing or (
                        stopping_room is not None and stopping_room < capture_window_m and range_rate > .25))
                    if capture_window_active:
                        # Keep the landing inside the currently cleared
                        # step while placing the foot ahead of the moving mass.
                        mujoco.mj_comPos(robot, neutral)
                        com = attitude.apply(neutral.subtree_com[pelvis])
                        stance_rate = 0. if stance_velocity is None else float(stance_velocity @ direction)
                        speed = float(np.clip(max(range_rate, stance_rate), 0., 1.))
                        height = max(.35, float(base_height + com[2]))
                        capture = float(com[:2] @ direction) + speed * np.sqrt(height / 9.81)
                        landing_forward = float(landing[:2] @ direction)
                        clearance = min(.08, max(0., command.forward_m - max(travel, landing_forward)))
                        capture_gain = (1. if finish_swing else
                                        float(np.clip(1. - stopping_room / capture_window_m, 0., 1.)))
                        brake_foot_offset = capture_gain * float(np.clip(capture - landing_forward, 0., clearance))
                        landing[:2] += brake_foot_offset * direction
                        if capture_lateral and stance_velocity is not None:
                            landing_lateral = float(landing[:2] @ lateral)
                            lateral_speed = float(np.clip(stance_velocity @ lateral, -.50, .50))
                            lateral_capture = float(com[:2] @ lateral) + lateral_speed * np.sqrt(height / 9.81)
                            candidate = landing_lateral + capture_gain * np.clip(
                                lateral_capture - landing_lateral, -.025, .025)
                            if abs(candidate) <= .23:
                                capture_lateral_offset = float(candidate - landing_lateral)
                                landing[:2] += capture_lateral_offset * lateral
                    if lateral_balance_step:
                        body_up = attitude.apply([0., 0., 1.])
                        lean = body_up[:2].copy()
                        limit = .03
                        if predict_lateral_lean:
                            lean_rate = np.cross(attitude.apply(angular_rate), body_up)[:2]
                            lean += .08 * lean_rate
                            limit = .015
                        lateral_step = .16 * (lean @ lateral)
                        if predict_lateral_lean and stance_velocity is not None:
                            lateral_step += .08 * (stance_velocity @ lateral)
                        lateral_balance_offset = float(np.clip(lateral_step, -limit, limit))
                        landing[:2] += lateral_balance_offset * lateral
                    swing = measured_ankles[active_swing]
                    if floor_landing:
                        swing_soles = sole_ids[robot.geom_bodyid[sole_ids] == foot_bodies[active_swing]]
                        sole_bottom = (attitude.apply(neutral.geom_xpos[swing_soles])[:, 2]
                                       - robot.geom_size[swing_soles, 0]).min()
                        landing[2] = swing[2] - sole_bottom - base_height
                    displacement = np.clip(landing - swing, [-.10, -.10, -.14], [.10, .10, .08])
                    positions[:, foot_references[active_swing], :] = swing + progression[:, None] * displacement
                    clearance = anchored_swing_clearance
                    if scale_swing_clearance:
                        clearance *= max(.45, np.sqrt(slowdown))
                    positions[:, foot_references[active_swing], 2] += clearance * np.sin(np.pi * phase)
                if waiting_for_support:
                    positions[:, foot_references, :] = measured_ankles
                    positions[:, pelvis_reference, :2] = np.clip(toward_support, -.10, .10)
            else:
                accumulated_swing_phase = 0.
            rotations = np.tile((turn * Rotation.from_quat(body_quat, scalar_first=True))
                                .as_quat(scalar_first=True), (len(offsets), 1, 1))
            positions[:, :, 2] += standing_height - base_height
            if anchor_feet and foot_reference and consecutive_step_ticks:
                positions[:, foot_references, 2] -= standing_height - base_height
            positions = attitude.inv().apply(positions.reshape(-1, 3)).reshape(positions.shape)
            rotations = ((attitude.inv() * Rotation.from_quat(rotations.reshape(-1, 4), scalar_first=True))
                         .as_quat(scalar_first=True).reshape(rotations.shape))
            standing = consecutive_step_ticks == 0
            mode = 7 if standing and full_body_stand else 4 if foot_reference and not standing else 0
            rate = angular_rate.copy()
            if visual_yaw_rate:
                rate[2] = yaw_rate
            target, _ = policy.act(attitude.as_quat(scalar_first=True), rate, q, velocity,
                                   positions, rotations, mode=mode)
            if not standing and gait_ankle_gain:
                # The floor normal supplies roll and pitch without a global pose.
                # Keep this correction smaller than the nominal gait range.
                correction = np.clip(gait_ankle_gain * (attitude.as_rotvec()[:2]
                                     + .09 * angular_rate[:2]), -.16, .16)
                target[pitch_joints] += correction[1]
                target[roll_joints] += correction[0]
            ankle_targets = positions[0, foot_references]
            gait_sample = {
                "tick": tick, "standing": standing, "decision": None if command is None else command.status,
                "waiting_for_support": waiting_for_support,
                "observed_closing_speed_m_s": range_rate,
                "observed_braking_speed_m_s": closing_rate,
                "observed_instant_closing_speed_m_s": instant_range_rate,
                "observed_stopping_room_m": stopping_room,
                "observed_floor_attitude_rotvec_rad": attitude.as_rotvec().tolist(),
                "observed_floor_angular_rate_rad_s": angular_rate.tolist(),
                "observed_stance_speed_m_s": (None if stance_velocity is None
                                               else float(np.linalg.norm(stance_velocity))),
                "command_speed_scale": slowdown,
                "approach_gait_blend": approach_blend,
                "brake_foot_offset_m": brake_foot_offset,
                "capture_lateral_offset_m": capture_lateral_offset,
                "capture_window_active": capture_window_active,
                "lateral_balance_offset_m": lateral_balance_offset,
                "pelvis_brake_offset_m": pelvis_brake_offset,
                "gait_period_s": gait_period,
                "braking_pause": braking_pause,
                "reference_heading_rad": yaw,
                "reference_body_yaw_rad": bounded_yaw,
                "foot_target_base_m": ankle_targets.tolist(),
                "foot_encoder_base_m": ankle_xyz.tolist(),
                "foot_error_m": np.linalg.norm(ankle_targets - ankle_xyz, axis=1).tolist(),
                "estimated_support_clearance_m": support_clearances,
                "estimated_foot_height_m": (attitude.apply(ankle_xyz)[:, 2] + base_height).tolist(),
            }
            supported_arrival = (standing and recovery_pose is not None and feet_near_floor
                                 and command is not None and command.status == "arrived")
            if standing and (joint_hold or balance_hold or support_hold):
                target = nominal.copy()
                if recovery_pose is not None:
                    blend = min(1., (tick - recovery_tick) / recovery_blend_ticks)
                    if smooth_recovery_blend:
                        blend = blend * blend * (3. - 2. * blend)
                    target = (1. - blend) * recovery_pose + blend * target
                    if land_swing:
                        neutral.qpos[3:7] = attitude.as_quat(scalar_first=True)
                        neutral.qpos[robot_encoder.qadr] = q
                        mujoco.mj_kinematics(robot, neutral)
                        mujoco.mj_comPos(robot, neutral)
                        sole_height = neutral.geom_xpos[sole_ids, 2] + base_height - robot.geom_size[sole_ids, 0]
                        foot_height = [float(sole_height[robot.geom_bodyid[sole_ids] == foot].min())
                                       for foot in foot_bodies]
                        if tick == recovery_tick:
                            recovery_heights.append(foot_height)
                        swing = int(np.argmax(foot_height))
                        if foot_height[swing] > .025:
                            landing_ticks += 1
                            dual_landing_ticks += int(min(foot_height) > .025)
                            foot = foot_bodies[swing]
                            columns = leg_columns[swing]
                            mujoco.mj_jacBody(robot, neutral, jacobian, None, foot)
                            leg_jacobian = jacobian[:, robot_encoder.vadr[columns]]
                            displacement = np.array([0., 0., -min(.035, foot_height[swing])])
                            delta = leg_jacobian.T @ np.linalg.solve(
                                leg_jacobian @ leg_jacobian.T + .002 * np.eye(3), displacement)
                            joint_limits = robot.jnt_range[robot_encoder.joints[columns]]
                            target[columns] = np.clip(q[columns] + delta, *joint_limits.T)
                balance_on_recovery = recovery_ankle_balance and recovery_pose is not None and feet_near_floor
                if balance_hold or balance_on_recovery:
                    tilt = attitude.as_rotvec()
                    gain = recovery_ankle_gain if balance_on_recovery else 1.
                    correction = np.clip(gain * (1.8 * tilt[:2] + .16 * angular_rate[:2]), -.24, .24)
                    target[pitch_joints] += correction[1]
                    target[roll_joints] += correction[0]
                    recovery_balance_ticks += int(balance_on_recovery)
                if recovery_ankle_rate_gain and recovery_pose is not None and feet_near_floor:
                    correction = np.clip(recovery_ankle_rate_gain * angular_rate[:2], -.12, .12)
                    target[pitch_joints] += correction[1]
                    target[roll_joints] += correction[0]
                    recovery_rate_ticks += 1
                if supported_arrival:
                    # Use each foot's encoder-derived orientation relative
                    # to the visible floor, including any stance asymmetry.
                    neutral.qpos[3:7] = attitude.as_quat(scalar_first=True)
                    neutral.qpos[robot_encoder.qadr] = q
                    mujoco.mj_kinematics(robot, neutral)
                    toe_axes = neutral.xmat[foot_bodies].reshape(-1, 3, 3)[:, :, 0]
                    foot_pitch = np.arctan2(-toe_axes[:, 2], np.linalg.norm(toe_axes[:, :2], axis=1))
                    gait_sample["arrival_foot_pitch_rad"] = foot_pitch.tolist()
                    if arrival_pelvis_shift:
                        # With both soles down, moving the feet forward
                        # relative to the pelvis requests a backward body
                        # shift. Keep each ankle's current orientation.
                        pitch = attitude.as_rotvec()[1]
                        retreat = float(np.clip(.10 * pitch, 0., .035))
                        foot_rotation_jacobian = np.empty_like(jacobian)
                        for foot, columns in zip(foot_bodies, leg_columns, strict=True):
                            mujoco.mj_jacBody(robot, neutral, jacobian, foot_rotation_jacobian, foot)
                            dofs = robot_encoder.vadr[columns]
                            foot_jacobian = np.vstack((jacobian[:, dofs], .15 * foot_rotation_jacobian[:, dofs]))
                            foot_delta = np.array([retreat, 0., 0., 0., 0., 0.])
                            delta = foot_jacobian.T @ np.linalg.solve(
                                foot_jacobian @ foot_jacobian.T + .003 * np.eye(6), foot_delta)
                            limits_for_leg = robot.jnt_range[robot_encoder.joints[columns]]
                            target[columns] = np.clip(q[columns] + np.clip(delta, -.10, .10), *limits_for_leg.T)
                        gait_sample["arrival_pelvis_retreat_m"] = retreat
            for _ in range(4):
                measured = data.qpos[encoder.qadr].copy()
                measured_velocity = (measured - previous_servo) / model.opt.timestep
                previous_servo = measured
                torque = stiffness * (target - measured) - damping * measured_velocity
                step_blend = min(1., consecutive_step_ticks / ramp_ticks) if ramp_ticks else 1.
                step_blend = min(step_blend, approach_blend)
                if not standing and not additive_gait_support:
                    step_blend = min(step_blend, 1. - gait_support_blend)
                gait_support_active = not standing and additive_gait_support
                if ((standing and (balance_hold or support_hold))
                        or (support_hold and (step_blend < 1. or gait_support_active))):
                    neutral.qpos[3:7] = attitude.as_quat(scalar_first=True)
                    neutral.qpos[robot_encoder.qadr] = measured
                    mujoco.mj_kinematics(robot, neutral)
                    mujoco.mj_comPos(robot, neutral)
                    mujoco.mj_rne(robot, neutral, 0, compensation)
                    active_soles = sole_ids
                    if support_hold and (not standing or (recover_support and recovery_pose is not None)):
                        centers = neutral.geom_xpos[sole_ids]
                        clearance = centers[:, 2] + base_height - robot.geom_size[sole_ids, 0]
                        # A lowest sole can still be airborne. Require proximity
                        # to the observed floor before applying a support wrench.
                        near_floor = np.abs(clearance) <= .025
                        active_soles = sole_ids[near_floor]
                        if len(active_soles):
                            support_heights = clearance[near_floor]
                            active_soles = active_soles[support_heights < support_heights.min() + .025]
                        support_unobserved_substeps += int(not len(active_soles))
                        if not len(active_soles):
                            previous_sole_offsets = {}
                            com_velocity.fill(0.)
                    if support_hold and len(active_soles):
                        centers = neutral.geom_xpos[active_soles]
                        relative = centers - neutral.subtree_com[pelvis]
                        acceleration = np.zeros(2)
                        pressure_offset = np.zeros(2)
                        if brake_support and standing and recovery_pose is not None:
                            # Compare only soles observed in both samples to avoid
                            # treating a shift in the support centroid as body motion.
                            offsets_by_sole = dict(zip(active_soles, -relative[:, :2], strict=True))
                            rates = [offset - previous_sole_offsets[sole]
                                     for sole, offset in offsets_by_sole.items()
                                     if sole in previous_sole_offsets]
                            if rates:
                                offset_rate = np.mean(rates, axis=0) / model.opt.timestep
                                com_velocity = .9 * com_velocity + .1 * np.clip(offset_rate, -1., 1.)
                            else:
                                com_velocity.fill(0.)
                            previous_sole_offsets = offsets_by_sole
                            com_offset = -relative[:, :2].mean(axis=0)
                            brake_velocity = com_velocity
                            if kinematic_support_brake and stance_velocity is not None:
                                # Dampen current base motion even when the goal is out of view.
                                brake_velocity = .5 * (com_velocity + np.clip(stance_velocity, -1., 1.))
                                kinematic_brake_substeps += 1
                            acceleration = np.clip(-brake_center_gain * com_offset - brake_damping * brake_velocity,
                                                   -brake_acceleration_limit, brake_acceleration_limit)
                            if (visual_support_brake and braking_pause and command.goal_bearing_rad is not None
                                    and (not visual_brake_arrival_only or command.status == "arrived")):
                                bearing = command.goal_bearing_rad
                                direction = np.array([np.cos(bearing), np.sin(bearing)])
                                acceleration -= visual_support_brake_gain * min(1.2, 1.5 * max(range_rate, 0.)) * direction
                            peak_brake_acceleration = max(peak_brake_acceleration,
                                                          float(np.linalg.norm(acceleration)))
                            com_height = max(.35, float(-relative[:, 2].mean()))
                            pressure_offset = -com_height * acceleration / 9.81
                        constraint = np.vstack((np.ones(len(active_soles)),
                                                4. * (relative[:, :2] - pressure_offset).T))
                        normal_forces, _ = nnls(constraint, [weight, 0., 0.])
                        load_fraction = float(normal_forces.sum() / weight)
                        gait_sample["lowest_fitted_support_load_fraction"] = min(
                            gait_sample.get("lowest_fitted_support_load_fraction", 1.), load_fraction)
                        for geom, force in zip(active_soles, normal_forces, strict=True):
                            mujoco.mj_jac(robot, neutral, jacobian, None,
                                          neutral.geom_xpos[geom], int(robot.geom_bodyid[geom]))
                            wrench = np.r_[acceleration / 9.81, 1.] * force
                            compensation -= jacobian.T @ wrench
                    if standing:
                        torque += compensation[robot_encoder.vadr]
                    else:
                        support_torque = (stiffness * (nominal - measured) - damping * measured_velocity
                                          + compensation[robot_encoder.vadr])
                        torque = step_blend * torque + (1. - step_blend) * support_torque
                        if gait_support_active:
                            torque += step_blend * gait_support_blend * compensation[robot_encoder.vadr]
                data.ctrl[encoder.actuators] = np.clip(torque, -limits, limits)
                mujoco.mj_step(model, data)
                if wall_id >= 0:
                    wall_contacts += sum(wall_id in contact.geom for contact in data.contact)
            # Evaluator only. No contact observations are passed to the policy.
            floor_id = model.geom("env_floor").id
            touching = {int(model.geom_bodyid[geom])
                        for contact in data.contact if floor_id in contact.geom
                        for geom in contact.geom if geom != floor_id and geom >= 0}
            gait_sample["evaluation_only_foot_on_floor"] = [
                model.body(f"{side}_ankle_roll_link").id in touching for side in ("left", "right")]
            goal_distance = float(np.linalg.norm(data.qpos[:2] - goal_xy))
            min_goal_distance = min(min_goal_distance, goal_distance)
            planar_speed = float(np.linalg.norm(data.qvel[:2]))
            upright = float(data.xmat[model.body("pelvis").id, 8])
            if goal_distance <= arrival_radius and arrival_entry_speed is None:
                arrival_entry_speed = planar_speed
            settled = (goal_distance <= arrival_radius and planar_speed <= .10
                       and np.linalg.norm(data.qvel[3:6]) <= .35 and upright >= .90
                       and all(gait_sample["evaluation_only_foot_on_floor"]))
            settled_time = settled_time + 4 * model.opt.timestep if settled else 0.
            longest_settled_time = max(longest_settled_time, settled_time)
            gait_sample.update(evaluation_only_distance_to_goal_m=goal_distance,
                               evaluation_only_planar_speed_m_s=planar_speed,
                               evaluation_only_settled_time_s=settled_time)
            gait_trace.append(gait_sample)
            if data.qpos[2] < .45 or upright < .65:
                fall = True
                break
    finally:
        with_camera.close()
    elapsed_s = float(data.time)
    distance_to_goal = float(np.linalg.norm(data.qpos[:2] - goal_xy))
    displacement = float(np.linalg.norm(data.qpos[:2]))
    if fall:
        failure = "fall"
    elif wall_contacts:
        failure = "wall_contact"
    elif floor_failure is not None:
        failure = "floor_lost"
    elif blocked:
        failure = ("blocked_stop_drift" if displacement > .025 else
                   "blocked_step_command" if step_count else
                   "blocked_stop_incomplete" if elapsed_s < 4.99 else None)
    else:
        failure = ("goal_not_reached" if distance_to_goal > arrival_radius else
                   "arrival_not_settled" if settled_time + 1e-9 < required_stop_time else None)
    result = {"blocked_layout": blocked, "lateral_goal": lateral_goal,
              "full_body_stand": full_body_stand, "joint_hold": joint_hold,
              "balance_hold": balance_hold, "support_hold": support_hold,
              "calibrated_start": calibrated_start, "walk_speed_m_s": walk_speed,
              "planning_ticks": planning_ticks, "ramp_ticks": ramp_ticks,
              "recover_support": recover_support, "land_swing": land_swing,
              "recovery_blend_ticks": recovery_blend_ticks,
              "smooth_recovery_blend": smooth_recovery_blend,
              "kinematic_brake_substeps": kinematic_brake_substeps,
              "recovery_balance_ticks": recovery_balance_ticks,
              "recovery_rate_ticks": recovery_rate_ticks,
              "recovery_ankle_rate_gain": recovery_ankle_rate_gain,
              "creep_progress_ticks": creep_progress_ticks,
              "creep_speed_limit_m_s": creep_speed_limit,
              "arrival_pelvis_shift": arrival_pelvis_shift,
              "approach_radius_m": approach_radius_m,
              "creep_stride_floor": creep_stride_floor,
              "recovery_ankle_gain": recovery_ankle_gain,
              "landing_ticks": landing_ticks, "recovery_foot_heights_m": recovery_heights,
              "brake_support": brake_support, "brake_damping": brake_damping,
              "brake_center_gain": brake_center_gain, "foot_reference": foot_reference,
              "yaw_limit_rad": yaw_limit, "tilt_limit_rad": tilt_limit,
              "preferred_turn_limit_rad": preferred_turn_limit_rad,
              "tilt_gait_scale": tilt_gait_scale,
              "instant_range_brake": instant_range_brake,
              "brake_acceleration_limit_m_s2": brake_acceleration_limit,
              "peak_brake_acceleration_m_s2": peak_brake_acceleration,
              "decisions": decisions, "first_rejection": first_rejection, "step_policy_ticks": step_count,
              "slow_ticks": slow_ticks, "slow_radius_m": slow_radius,
              "range_brake": range_brake, "peak_approach_speed_m_s": peak_approach_speed,
              "approach_support_ticks": approach_support_ticks,
              "approach_gait_floor": approach_gait_floor,
              "visual_yaw_rate": visual_yaw_rate, "peak_visual_yaw_rate_rad_s": peak_visual_yaw_rate,
              "gait_ankle_gain": gait_ankle_gain,
              "anchor_feet": anchor_feet,
              "support_gate": support_gate, "support_wait_ticks": support_wait_ticks,
              "stride_m": stride_m,
              "brake_foot": brake_foot,
              "capture_brake_foot": capture_brake_foot,
              "capture_lateral": capture_lateral,
              "floor_landing": floor_landing,
              "braking_deceleration_m_s2": braking_deceleration,
              "gait_support_blend": gait_support_blend,
              "additive_gait_support": additive_gait_support,
              "swing_period_ticks": swing_period_ticks,
              "turn_swing_extension_s": turn_swing_extension,
              "stance_shift_phase_exponent": stance_shift_phase_exponent,
              "adaptive_swing_period": adaptive_swing_period,
              "braking_pause_ticks": braking_pause_ticks,
              "brake_resume_rate_m_s": brake_resume_rate,
              "final_approach_scale": final_approach_scale,
              "brake_wait_ticks": brake_wait_ticks,
              "visual_support_brake": visual_support_brake,
              "visual_support_brake_gain": visual_support_brake_gain,
              "visual_brake_arrival_only": visual_brake_arrival_only,
              "anchored_swing_clearance_m": anchored_swing_clearance,
              "anchored_stance_width_m": anchored_stance_width,
              "lateral_balance_step": lateral_balance_step,
              "predict_lateral_lean": predict_lateral_lean,
              "stance_guided_pelvis": stance_guided_pelvis,
              "dense_floor_recoveries": dense_floor_recoveries,
              "measured_stance": measured_stance, "stance_overrides": stance_overrides,
              "floor_updates": floor_updates, "floor_lost": floor_failure is not None,
              "support_unobserved_substeps": support_unobserved_substeps,
              "dual_landing_ticks": dual_landing_ticks,
              "floor_update_ticks": floor_update_ticks,
              "floor_attitude_gain": floor_attitude_gain,
              "pelvis_range_brake": pelvis_range_brake,
              "scale_swing_clearance": scale_swing_clearance,
              "floor_failure": floor_failure, "final_xy_m": data.qpos[:2].tolist(),
              "final_base_euler_deg": Rotation.from_quat(data.qpos[3:7], scalar_first=True)
              .as_euler("xyz", degrees=True).tolist(),
              "fell": fall, "wall_contacts": wall_contacts,
              "duration_s": elapsed_s, "distance_to_goal_m": distance_to_goal,
              "minimum_distance_to_goal_m": min_goal_distance,
              "arrival_entry_speed_m_s": arrival_entry_speed,
              "final_settled_arrival_s": settled_time,
              "longest_settled_arrival_s": longest_settled_time,
              "displacement_m": displacement, "failure": failure, "success": failure is None}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "foot_tracking_evaluation.json").write_text(json.dumps(gait_trace) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--blocked", action="store_true")
    parser.add_argument("--lateral-goal", action="store_true")
    parser.add_argument("--slow-radius", type=float, default=0.)
    parser.add_argument("--range-brake", action="store_true")
    parser.add_argument("--instant-range-brake", action="store_true")
    parser.add_argument("--creep-progress", action="store_true")
    parser.add_argument("--creep-speed-limit", type=float, default=.10)
    parser.add_argument("--arrival-pelvis-shift", action="store_true")
    parser.add_argument("--approach-radius", type=float, default=.30)
    parser.add_argument("--creep-stride-floor", type=float, default=.60)
    parser.add_argument("--approach-gait-floor", type=float, default=.15)
    parser.add_argument("--approach-support", action="store_true")
    parser.add_argument("--visual-yaw-rate", action="store_true")
    parser.add_argument("--gait-ankle-gain", type=float, default=0.)
    parser.add_argument("--anchor-feet", action="store_true")
    parser.add_argument("--measured-stance", action="store_true")
    parser.add_argument("--support-gate", action="store_true")
    parser.add_argument("--stride-m", type=float, default=.10)
    parser.add_argument("--brake-foot", action="store_true")
    parser.add_argument("--capture-brake-foot", action="store_true")
    parser.add_argument("--capture-lateral", action="store_true")
    parser.add_argument("--floor-landing", action="store_true")
    parser.add_argument("--braking-deceleration", type=float, default=.5)
    parser.add_argument("--gait-support-blend", type=float, default=0.)
    parser.add_argument("--additive-gait-support", action="store_true")
    parser.add_argument("--swing-period-ticks", type=int, default=24)
    parser.add_argument("--adaptive-swing-period", action="store_true")
    parser.add_argument("--turn-swing-extension", type=float, default=0.)
    parser.add_argument("--final-approach-scale", type=float, default=1.)
    parser.add_argument("--brake-resume-rate", type=float, default=.12)
    parser.add_argument("--stop-before-arrival", action="store_true")
    parser.add_argument("--visual-support-brake", action="store_true")
    parser.add_argument("--visual-support-brake-gain", type=float, default=1.)
    parser.add_argument("--visual-brake-arrival-only", action="store_true")
    parser.add_argument("--anchored-swing-clearance", type=float, default=.045)
    parser.add_argument("--finish-swing-before-brake", action="store_true")
    parser.add_argument("--anchored-stance-width", type=float, default=.21)
    parser.add_argument("--lateral-balance-step", action="store_true")
    parser.add_argument("--predict-lateral-lean", action="store_true")
    parser.add_argument("--stance-guided-pelvis", action="store_true")
    parser.add_argument("--stance-shift-phase-exponent", type=float, default=1.)
    parser.add_argument("--dense-floor-recovery", action="store_true")
    parser.add_argument("--floor-update-ticks", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--floor-attitude-gain", type=float, default=1.)
    parser.add_argument("--pelvis-range-brake", action="store_true")
    parser.add_argument("--scale-swing-clearance", action="store_true")
    standing = parser.add_mutually_exclusive_group()
    standing.add_argument("--full-body-stand", action="store_true")
    standing.add_argument("--joint-hold", action="store_true")
    standing.add_argument("--balance-hold", action="store_true")
    standing.add_argument("--support-hold", action="store_true")
    parser.add_argument("--calibrated-start", action="store_true")
    parser.add_argument("--walk-speed", type=float, default=.30)
    parser.add_argument("--planning-ticks", type=int, default=20)
    parser.add_argument("--ramp-ticks", type=int, default=0)
    parser.add_argument("--recover-support", action="store_true")
    parser.add_argument("--recovery-blend-ticks", type=int, default=25)
    parser.add_argument("--smooth-recovery-blend", action="store_true")
    parser.add_argument("--land-swing", action="store_true")
    parser.add_argument("--brake-acceleration-limit", type=float, default=.8)
    parser.add_argument("--brake-center-gain", type=float, default=3.)
    parser.add_argument("--brake-damping", type=float, default=1.7)
    parser.add_argument("--brake-support", action="store_true")
    parser.add_argument("--kinematic-support-brake", action="store_true")
    parser.add_argument("--recovery-ankle-balance", action="store_true")
    parser.add_argument("--recovery-ankle-rate-gain", type=float, default=0.)
    parser.add_argument("--recovery-ankle-gain", type=float, default=1.)
    parser.add_argument("--foot-reference", action="store_true")
    parser.add_argument("--yaw-limit", type=float, default=.55)
    parser.add_argument("--preferred-turn-limit", type=float)
    parser.add_argument("--tilt-limit", type=float, default=0.)
    parser.add_argument("--tilt-gait-scale", action="store_true")
    args = parser.parse_args()
    if args.recovery_blend_ticks < 1:
        parser.error("--recovery-blend-ticks must be positive")
    if args.smooth_recovery_blend and not args.recover_support:
        parser.error("--smooth-recovery-blend requires --recover-support")
    if args.kinematic_support_brake and not args.brake_support:
        parser.error("--kinematic-support-brake requires --brake-support")
    if args.creep_progress and not args.range_brake:
        parser.error("--creep-progress requires --range-brake")
    if args.arrival_pelvis_shift and not (args.support_hold and args.recover_support):
        parser.error("--arrival-pelvis-shift requires standing support recovery")
    if not .24 <= args.approach_radius <= .30:
        parser.error("--approach-radius must be in [.24, .30] m")
    if not .10 <= args.creep_speed_limit < .20 or (
            args.creep_speed_limit != .10 and not args.creep_progress):
        parser.error("--creep-speed-limit requires short steps and a speed in [.10, .20) m/s")
    if args.instant_range_brake and not args.range_brake:
        parser.error("--instant-range-brake requires --range-brake")
    if not 0. < args.creep_stride_floor <= 1. or (args.creep_stride_floor != .60 and not args.creep_progress):
        parser.error("--creep-stride-floor must be in (0, 1] and requires --creep-progress")
    if args.recovery_ankle_balance and not (args.support_hold and args.recover_support):
        parser.error("--recovery-ankle-balance requires --support-hold and --recover-support")
    if not 0. <= args.recovery_ankle_rate_gain <= .35 or (
            args.recovery_ankle_rate_gain and not (args.support_hold and args.recover_support)):
        parser.error("--recovery-ankle-rate-gain must be in [0, 0.35] and requires support recovery")
    if not 0. < args.recovery_ankle_gain <= 1. or (args.recovery_ankle_gain != 1. and not args.recovery_ankle_balance):
        parser.error("--recovery-ankle-gain must be in (0, 1] and requires --recovery-ankle-balance")
    if not 0 < args.walk_speed <= .30 or args.planning_ticks < 1 or args.ramp_ticks < 0:
        parser.error("Require 0 < walk speed <= .30, positive planning ticks and nonnegative ramp ticks")
    if not 0 <= args.yaw_limit <= .55:
        parser.error("--yaw-limit must be between 0 and .55 radians")
    if args.preferred_turn_limit is not None and not 0. <= args.preferred_turn_limit <= .55:
        parser.error("--preferred-turn-limit must be between 0 and .55 radians")
    if not 0. < args.final_approach_scale <= 1.:
        parser.error("--final-approach-scale must be in (0, 1]")
    if not 0. <= args.brake_resume_rate < .20:
        parser.error("--brake-resume-rate must be in [0, 0.20) m/s")
    if not 0. < args.brake_acceleration_limit <= 2.:
        parser.error("--brake-acceleration-limit must be in (0, 2] m/s²")
    if not 0. <= args.brake_center_gain <= 6.:
        parser.error("--brake-center-gain must be in [0, 6]")
    if not 0. <= args.brake_damping <= 5.:
        parser.error("--brake-damping must be in [0, 5]")
    if (args.land_swing or args.brake_support) and not (args.support_hold and args.recover_support):
        parser.error("--land-swing and --brake-support require --support-hold and --recover-support")
    if args.blocked and args.lateral_goal:
        parser.error("--blocked and --lateral-goal describe different evaluation layouts")
    if args.slow_radius and not .30 < args.slow_radius <= 1.0:
        parser.error("--slow-radius must be zero or between .30 and 1.0 m")
    if not 0. < args.approach_gait_floor <= 1.:
        parser.error("--approach-gait-floor must be in (0, 1]")
    if args.approach_support and not (args.range_brake and args.support_hold):
        parser.error("--approach-support requires --range-brake and --support-hold")
    if not -1. <= args.gait_ankle_gain <= 1.:
        parser.error("--gait-ankle-gain must be within ±1")
    if args.anchor_feet and not args.foot_reference:
        parser.error("--anchor-feet requires --foot-reference")
    if args.measured_stance and not args.anchor_feet:
        parser.error("--measured-stance requires --anchor-feet")
    if args.support_gate and not args.anchor_feet:
        parser.error("--support-gate requires --anchor-feet")
    if not 0. < args.stride_m <= .10:
        parser.error("--stride-m must be above zero and at most 0.10 m")
    if args.brake_foot and not (args.anchor_feet and args.range_brake):
        parser.error("--brake-foot requires --anchor-feet and --range-brake")
    if args.floor_landing and not args.anchor_feet:
        parser.error("--floor-landing requires --anchor-feet")
    if not 0. < args.braking_deceleration <= 1.:
        parser.error("--braking-deceleration must be above zero and at most 1 m/s²")
    if not 0. <= args.gait_support_blend <= .5 or (args.gait_support_blend and not args.support_hold):
        parser.error("--gait-support-blend must be in [0, .5] and requires --support-hold")
    if args.additive_gait_support and not args.gait_support_blend:
        parser.error("--additive-gait-support requires a nonzero --gait-support-blend")
    if not 16 <= args.swing_period_ticks <= 40:
        parser.error("--swing-period-ticks must be in [16, 40]")
    if args.adaptive_swing_period and (not args.foot_reference or args.support_gate):
        parser.error("--adaptive-swing-period requires foot references with continuous phase")
    if not 0. <= args.turn_swing_extension <= .12:
        parser.error("--turn-swing-extension must be in [0, 0.12] seconds")
    if not .5 <= args.stance_shift_phase_exponent <= 1. or (
            args.stance_shift_phase_exponent != 1. and not args.stance_guided_pelvis):
        parser.error("--stance-shift-phase-exponent must be in [.5, 1] and requires --stance-guided-pelvis")
    if args.turn_swing_extension and (not args.foot_reference or args.support_gate or args.adaptive_swing_period):
        parser.error("--turn-swing-extension requires foot references with continuous phase and a fixed base period")
    if args.stop_before_arrival and not (args.range_brake and args.brake_support):
        parser.error("--stop-before-arrival requires range braking and support braking")
    if args.visual_support_brake and not args.stop_before_arrival:
        parser.error("--visual-support-brake requires --stop-before-arrival")
    if args.visual_brake_arrival_only and not args.visual_support_brake:
        parser.error("--visual-brake-arrival-only requires --visual-support-brake")
    if not 0. < args.visual_support_brake_gain <= 1. or (
            args.visual_support_brake_gain != 1. and not args.visual_support_brake):
        parser.error("--visual-support-brake-gain must be in (0, 1] and requires --visual-support-brake")
    if not 0. < args.anchored_swing_clearance <= .08:
        parser.error("--anchored-swing-clearance must be above zero and at most .08 m")
    if args.finish_swing_before_brake and not args.stop_before_arrival:
        parser.error("--finish-swing-before-brake requires --stop-before-arrival")
    if args.capture_brake_foot and not (args.anchor_feet and args.finish_swing_before_brake and not args.brake_foot):
        parser.error("--capture-brake-foot requires anchored feet and swing completion before braking")
    if args.capture_lateral and not args.capture_brake_foot:
        parser.error("--capture-lateral requires --capture-brake-foot")
    if not .16 <= args.anchored_stance_width <= .26:
        parser.error("--anchored-stance-width must be in [.16, .26] m")
    if args.lateral_balance_step and not args.anchor_feet:
        parser.error("--lateral-balance-step requires --anchor-feet")
    if args.predict_lateral_lean and not args.lateral_balance_step:
        parser.error("--predict-lateral-lean requires --lateral-balance-step")
    if args.stance_guided_pelvis and not args.foot_reference:
        parser.error("--stance-guided-pelvis requires --foot-reference")
    if not .25 <= args.floor_attitude_gain <= 1.:
        parser.error("--floor-attitude-gain must be in [.25, 1]")
    if args.pelvis_range_brake and not (args.foot_reference and args.range_brake):
        parser.error("--pelvis-range-brake requires foot references and range braking")
    if args.scale_swing_clearance and not (args.anchor_feet and args.range_brake):
        parser.error("--scale-swing-clearance requires anchored feet and range braking")
    result = run(args.output, args.blocked, args.full_body_stand, args.joint_hold,
                 args.balance_hold, args.calibrated_start, args.support_hold,
                 args.walk_speed, args.planning_ticks, args.ramp_ticks, args.recover_support,
                 args.land_swing, args.brake_support, args.foot_reference, args.yaw_limit,
                 args.tilt_limit, args.lateral_goal, args.slow_radius, args.range_brake,
                 args.approach_support, args.visual_yaw_rate, args.gait_ankle_gain, args.anchor_feet,
                 args.measured_stance, support_gate=args.support_gate, stride_m=args.stride_m,
                 brake_foot=args.brake_foot, floor_landing=args.floor_landing,
                 braking_deceleration=args.braking_deceleration, gait_support_blend=args.gait_support_blend,
                 additive_gait_support=args.additive_gait_support, swing_period_ticks=args.swing_period_ticks,
                 adaptive_swing_period=args.adaptive_swing_period, stop_before_arrival=args.stop_before_arrival,
                 visual_support_brake=args.visual_support_brake,
                 anchored_swing_clearance=args.anchored_swing_clearance,
                 finish_swing_before_brake=args.finish_swing_before_brake,
                 anchored_stance_width=args.anchored_stance_width,
                 lateral_balance_step=args.lateral_balance_step, predict_lateral_lean=args.predict_lateral_lean,
                 stance_guided_pelvis=args.stance_guided_pelvis, dense_floor_recovery=args.dense_floor_recovery,
                 floor_update_ticks=args.floor_update_ticks, floor_attitude_gain=args.floor_attitude_gain,
                 pelvis_range_brake=args.pelvis_range_brake, scale_swing_clearance=args.scale_swing_clearance,
                 approach_gait_floor=args.approach_gait_floor, brake_damping=args.brake_damping,
                 brake_acceleration_limit=args.brake_acceleration_limit,
                 brake_resume_rate=args.brake_resume_rate, final_approach_scale=args.final_approach_scale,
                 brake_center_gain=args.brake_center_gain, recovery_blend_ticks=args.recovery_blend_ticks,
                 kinematic_support_brake=args.kinematic_support_brake,
                 recovery_ankle_balance=args.recovery_ankle_balance, recovery_ankle_gain=args.recovery_ankle_gain,
                 visual_support_brake_gain=args.visual_support_brake_gain, creep_progress=args.creep_progress,
                 creep_speed_limit=args.creep_speed_limit,
                 arrival_pelvis_shift=args.arrival_pelvis_shift,
                 approach_radius_m=args.approach_radius,
                 creep_stride_floor=args.creep_stride_floor,
                 turn_swing_extension=args.turn_swing_extension,
                 stance_shift_phase_exponent=args.stance_shift_phase_exponent,
                 preferred_turn_limit_rad=args.preferred_turn_limit, tilt_gait_scale=args.tilt_gait_scale,
                 instant_range_brake=args.instant_range_brake,
                 smooth_recovery_blend=args.smooth_recovery_blend,
                 recovery_ankle_rate_gain=args.recovery_ankle_rate_gain,
                 capture_brake_foot=args.capture_brake_foot, capture_lateral=args.capture_lateral,
                 visual_brake_arrival_only=args.visual_brake_arrival_only)
    print(json.dumps(result))
    sys.exit(not result["success"])
