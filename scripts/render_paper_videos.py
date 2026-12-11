"""Render full photorealistic MuJoCo Warp 4.0.1 Gaussian-splat MP4 videos for both paper cases."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_skill_lab.perception.realistic_objects import (
    add_realistic_support_and_object,
    clean_splats_for_humanoid,
    hide_env_proxy_meshes,
)
from humanoid_skill_lab.perception.warp_scene import WarpSceneCamera, registered_splats
from humanoid_skill_lab.skills.wholebody_mobile import (
    LEFT_HAND_CLOSED,
    RIGHT_HAND_CLOSED,
    default_spec,
    lerp,
    slerp_quat,
    smoothstep,
)
from scene_reconstruction.navigation import collision_grid, plan
from scene_reconstruction.scalebfm import RobotState, ScaleBFM, build_robot_scene


def _lookat_xmat(cam_pos: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    forward = target - cam_pos
    forward = forward / (np.linalg.norm(forward) + 1e-9)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    return np.column_stack([right, cam_up, -forward])


def _pick_smooth_camera_xy(
    robot_xy: np.ndarray,
    corridor_dir: np.ndarray,
    preferred_side_sign: float,
    grid: dict,
    prev_cam_xy: np.ndarray | None,
) -> np.ndarray:
    """Pick an unobstructed oblique camera XY with strong preference for staying near prev_cam_xy."""
    clr = grid["clearance"]
    res = grid["resolution"]
    ny, nx = clr.shape
    side = np.array([-corridor_dir[1], corridor_dir[0]]) * preferred_side_sign

    # Candidate offsets on the preferred side first, with fallback angles if a wall is close
    candidates = [
        robot_xy + 1.40 * corridor_dir + 1.15 * side,
        robot_xy + 1.25 * corridor_dir + 1.35 * side,
        robot_xy + 1.60 * corridor_dir + 0.75 * side,
        robot_xy + 0.85 * corridor_dir + 1.45 * side,
        robot_xy - 1.35 * corridor_dir + 1.15 * side,
        robot_xy + 1.40 * corridor_dir - 1.15 * side,
        robot_xy - 1.35 * corridor_dir - 1.15 * side,
    ]
    best_score = -1e9
    best_xy = candidates[0]
    for rank, cand in enumerate(candidates):
        ts = np.linspace(0.08, 1.0, 18)
        pts = robot_xy[None, :] * (1.0 - ts[:, None]) + cand[None, :] * ts[:, None]
        cs = np.round(pts / res).astype(int)
        if not np.all((cs[:, 0] >= 0) & (cs[:, 0] < nx) & (cs[:, 1] >= 0) & (cs[:, 1] < ny)):
            continue
        ray_min = float(clr[cs[:, 1], cs[:, 0]].min())
        cam_clr = float(clr[cs[-1, 1], cs[-1, 0]])
        # Strongly reward clear line-of-sight and continuity with previous camera position
        continuity = -0.18 * float(np.linalg.norm(cand - prev_cam_xy)) if prev_cam_xy is not None else 0.0
        pref_bonus = 0.08 if rank < 4 else 0.0
        score = min(ray_min, cam_clr) + 0.12 * cam_clr + continuity + pref_bonus
        if score > best_score:
            best_score = score
            best_xy = cand
    if prev_cam_xy is not None:
        return 0.88 * prev_cam_xy + 0.12 * best_xy
    return best_xy


def render_warp_video(
    task_kind: str,
    scene_name: str,
    corridor: tuple[tuple[float, float], tuple[float, float]],
    video_path: Path,
    work_dir: Path,
    *,
    preferred_side_sign: float = 1.0,
    resolution: tuple[int, int] = (768, 512),
    step_stride: int = 4,  # 50 Hz / 4 = 12.5 fps (saved at 15 fps for crisp real-time+ pacing)
    fps: int = 15,
    device: str = "cuda",
) -> dict:
    t0 = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    video_path.parent.mkdir(parents=True, exist_ok=True)

    task = replace(default_spec(task_kind, scene_name), start_xy=corridor[0], end_xy=corridor[1])
    scene_xml = task.scene_dir / "scene.xml"
    splats_path = task.scene_dir / "scene.spz"
    manifest = json.loads((task.scene_dir / "manifest.json").read_text())

    sm = mujoco.MjModel.from_xml_path(str(scene_xml))
    sd = mujoco.MjData(sm)
    mujoco.mj_forward(sm, sd)
    grid = collision_grid(sm, sd, manifest["dimensions"], radius=0.35)
    path = plan(grid, list(task.start_xy), list(task.end_xy))
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    planned_path_length = float(arc[-1])

    walk_vec = path[-1] - path[0]
    corridor_yaw = math.atan2(float(walk_vec[1]), float(walk_vec[0]))
    end_corridor_yaw = math.atan2(float(path[-1, 1] - path[-2, 1]), float(path[-1, 0] - path[-2, 0]))
    use_side_pedestals = task.task_kind == "bimanual_carry_5m"
    start_yaw = corridor_yaw - math.pi / 2.0 if use_side_pedestals else corridor_yaw
    end_yaw = end_corridor_yaw - math.pi / 2.0 if use_side_pedestals else end_corridor_yaw
    start_frame = Rotation.from_euler("z", start_yaw - math.pi / 2.0)
    end_frame = Rotation.from_euler("z", end_yaw - math.pi / 2.0)

    if task.task_kind == "ground_pick_5m":
        obj_local = np.array([0.0, 0.42, 0.0])
        dest_local = np.array([0.0, 0.36, 0.0])
    else:
        obj_local = np.array([0.0, 0.43, 0.0])
        dest_local = np.array([0.0, 0.43, 0.0])

    start_root_xy = np.array(path[0], dtype=float)
    end_root_xy = np.array(path[-1], dtype=float)
    obj_start_world = np.r_[start_root_xy, 0.0] + start_frame.apply(obj_local)
    dest_center_world = np.r_[end_root_xy, 0.0] + end_frame.apply(dest_local)

    source = ROOT / "vendor/ScaleBFM"
    robot_dir = source / "ScaleBridge/scalebridge/data/robot/g1_29dof"
    robot_xml = robot_dir / "g1_29dof_dex3.xml"
    fk_robot_xml = robot_dir / "g1_29dof.xml"

    def configure(spec_xml):
        add_realistic_support_and_object(
            spec_xml,
            task,
            start_frame,
            end_frame,
            obj_start_world,
            dest_center_world,
            work_dir / "textures",
        )
        spec_xml.worldbody.add_camera(name="video_cam", pos=[0.0, 0.0, 1.5], fovy=52.0)

    m = build_robot_scene(
        robot_xml,
        scene_xml,
        work_dir / "scene_composed.xml",
        head_camera=False,
        configure=configure,
        realistic_robot=True,
    )
    hide_env_proxy_meshes(m)
    d = mujoco.MjData(m)
    policy = ScaleBFM(
        source,
        ROOT / "checkpoints/scalebfm_m.pt",
        ROOT / "checkpoints/scalebfm_m_metadata.json",
        fk_robot_xml,
        work_dir / "bfm",
        device=device,
    )
    state = RobotState(m, policy.metadata)

    rootqa, rootva = state.root_qadr, state.root_vadr
    d.qpos[state.qadr] = policy.metadata["default_dof_pos"]
    d.qpos[rootqa : rootqa + 3] = [start_root_xy[0], start_root_xy[1], task.stand_pelvis_z]
    d.qpos[rootqa + 3 : rootqa + 7] = Rotation.from_euler("z", start_yaw).as_quat(scalar_first=True)

    finger_joints = [i for i in range(m.njnt) if (m.joint(i).name or "").startswith(("left_hand_", "right_hand_"))]
    fingers = {m.joint(j).name: j for j in finger_joints}
    actuators = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}

    mujoco.mj_forward(m, d)
    initial_pos = d.xpos[state.selected_bodies].copy()
    initial_quat = d.xquat[state.selected_bodies].copy()

    pelvis_idx = policy.metadata["selected_body_names"].index("pelvis")
    lw_idx = policy.metadata["selected_body_names"].index("left_wrist_yaw_link")
    rw_idx = policy.metadata["selected_body_names"].index("right_wrist_yaw_link")
    lw_id = m.body("left_wrist_yaw_link").id
    rw_id = m.body("right_wrist_yaw_link").id
    obj_id = m.body("task_object").id
    cam_id = m.camera("video_cam").id

    raw_splats = registered_splats(splats_path, manifest["worldlabs_native_to_sim"])
    splats = clean_splats_for_humanoid(
        raw_splats,
        path,
        extra_clear_xy=[obj_start_world[:2], dest_center_world[:2]],
        corridor_radius_m=0.45,
        floor_band_max_z=0.14,
    )
    warp_cam = WarpSceneCamera(
        m,
        d,
        "video_cam",
        splats,
        resolution=resolution,
        rgb_groups=(1, 2),
        depth_groups=(1, 2),
        use_shadows=True,
        samples_per_pixel=2,
    )

    r_palm_inward_local = Rotation.from_matrix(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))
    l_palm_inward_local = Rotation.from_matrix(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))

    init_root_pos = initial_pos[pelvis_idx].copy()
    init_lw_local = start_frame.inv().apply(initial_pos[lw_idx] - init_root_pos)
    init_rw_local = start_frame.inv().apply(initial_pos[rw_idx] - init_root_pos)
    init_lw_rot_local = start_frame.inv() * Rotation.from_quat(initial_quat[lw_idx], scalar_first=True)
    init_rw_rot_local = start_frame.inv() * Rotation.from_quat(initial_quat[rw_idx], scalar_first=True)

    walk_duration = planned_path_length / task.walk_speed_m_s
    turn_dur = 2.8 if use_side_pedestals else 0.0
    if task.task_kind == "ground_pick_5m":
        t_settle, t_crouch, t_descend, t_close, t_stand = 2.0, 6.0, 8.5, 10.5, 14.5
        t_turn1_end = t_stand
        t_walk_start = t_turn1_end
        t_walk_end = t_walk_start + walk_duration
        t_turn2_end = t_walk_end
        t_place_crouch = t_turn2_end + 4.0
        t_release = t_place_crouch + 1.5
        t_total = t_release + 3.0
    else:
        t_settle, t_flank, t_squeeze, t_lift = 2.0, 5.5, 8.0, 10.5
        t_turn1_end = t_lift + turn_dur
        t_walk_start = t_turn1_end
        t_walk_end = t_walk_start + walk_duration
        t_turn2_end = t_walk_end + turn_dur
        t_lower = t_turn2_end + 3.0
        t_release = t_lower + 1.5
        t_total = t_release + 2.0

    def path_pose(s: float):
        s = float(np.clip(s, 0.0, planned_path_length))
        xy = np.array([np.interp(s, arc, path[:, 0]), np.interp(s, arc, path[:, 1])], dtype=float)
        ahead = min(s + 0.25, planned_path_length)
        behind = max(0.0, s - 0.15)
        tan = np.array([
            np.interp(ahead, arc, path[:, 0]) - np.interp(behind, arc, path[:, 0]),
            np.interp(ahead, arc, path[:, 1]) - np.interp(behind, arc, path[:, 1]),
        ])
        yaw = math.atan2(float(tan[1]), float(tan[0])) if np.linalg.norm(tan) > 1e-6 else corridor_yaw
        return xy, yaw

    def targets(t: float):
        pos = initial_pos.copy()
        quat = initial_quat.copy()
        if t <= t_walk_start:
            s = 0.0
            root_xy, walk_yaw0 = path_pose(0.0)
            if use_side_pedestals and t > (t_turn1_end - turn_dur):
                cur_yaw = lerp(start_yaw, walk_yaw0, smoothstep((t - (t_turn1_end - turn_dur)) / turn_dur))
            else:
                cur_yaw = start_yaw
        elif t >= t_walk_end:
            s = planned_path_length
            root_xy, walk_yaw1 = path_pose(planned_path_length)
            if use_side_pedestals and t < t_turn2_end:
                cur_yaw = lerp(walk_yaw1, end_yaw, smoothstep((t - t_walk_end) / turn_dur))
            elif use_side_pedestals:
                cur_yaw = end_yaw
            else:
                cur_yaw = walk_yaw1
        else:
            s = (t - t_walk_start) * task.walk_speed_m_s
            root_xy, cur_yaw = path_pose(s)
        cur_frame = Rotation.from_euler("z", cur_yaw - math.pi / 2.0)
        root_rot = Rotation.from_euler("z", cur_yaw)
        pelvis_z = task.stand_pelvis_z
        close_l = close_r = 0.0
        lw_local, rw_local = init_lw_local.copy(), init_rw_local.copy()
        lw_rot_local, rw_rot_local = init_lw_rot_local, init_rw_rot_local
        mode = 0 if t < t_settle else 2

        init_lw_w = np.array([init_lw_local[0], init_lw_local[1], init_root_pos[2] + init_lw_local[2]])
        init_rw_w = np.array([init_rw_local[0], init_rw_local[1], init_root_pos[2] + init_rw_local[2]])

        if task.task_kind == "ground_pick_5m":
            obj_center_z = task.object_size[2] / 2.0
            flank_l = np.array([-task.bimanual_flank_x, obj_local[1] + task.bimanual_wrist_y, obj_center_z + task.bimanual_wrist_z])
            flank_r = np.array([+task.bimanual_flank_x, obj_local[1] + task.bimanual_wrist_y, obj_center_z + task.bimanual_wrist_z])
            sq_l = np.array([-task.bimanual_squeeze_x, obj_local[1] + task.bimanual_wrist_y, obj_center_z + task.bimanual_wrist_z])
            sq_r = np.array([+task.bimanual_squeeze_x, obj_local[1] + task.bimanual_wrist_y, obj_center_z + task.bimanual_wrist_z])
            carry_l = np.array([-task.bimanual_squeeze_x, 0.31, 0.90])
            carry_r = np.array([+task.bimanual_squeeze_x, 0.31, 0.90])
            place_z = task.object_size[2] / 2.0 + 0.025
            place_l = np.array([-task.bimanual_squeeze_x, dest_local[1] + task.bimanual_wrist_y, place_z + task.bimanual_wrist_z])
            place_r = np.array([+task.bimanual_squeeze_x, dest_local[1] + task.bimanual_wrist_y, place_z + task.bimanual_wrist_z])
            open_l = place_l + np.array([-0.10, -0.05, 0.12])
            open_r = place_r + np.array([+0.10, -0.05, 0.12])

            if t < t_settle:
                pass
            elif t < t_crouch:
                u = smoothstep((t - t_settle) / (t_crouch - t_settle))
                pelvis_z = lerp(task.stand_pelvis_z, task.crouch_pelvis_z, u)
                lw_w, rw_w = lerp(init_lw_w, flank_l, u), lerp(init_rw_w, flank_r, u)
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = Rotation.from_quat(slerp_quat(init_lw_rot_local.as_quat(scalar_first=True), l_palm_inward_local.as_quat(scalar_first=True), u), scalar_first=True)
                rw_rot_local = Rotation.from_quat(slerp_quat(init_rw_rot_local.as_quat(scalar_first=True), r_palm_inward_local.as_quat(scalar_first=True), u), scalar_first=True)
            elif t < t_descend:
                u = smoothstep((t - t_crouch) / (t_descend - t_crouch))
                pelvis_z = task.crouch_pelvis_z
                lw_w, rw_w = lerp(flank_l, sq_l, u), lerp(flank_r, sq_r, u)
                lw_local, rw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z]), np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local
                close_l = close_r = 0.65 * u
            elif t < t_close:
                pelvis_z = task.crouch_pelvis_z
                lw_local, rw_local = np.array([sq_l[0], sq_l[1], sq_l[2] - pelvis_z]), np.array([sq_r[0], sq_r[1], sq_r[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_stand:
                u = smoothstep((t - t_close) / (t_stand - t_close))
                pelvis_z = lerp(task.crouch_pelvis_z, task.stand_pelvis_z, u)
                lw_w, rw_w = lerp(sq_l, carry_l, u), lerp(sq_r, carry_r, u)
                lw_local, rw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z]), np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_walk_end:
                lw_local, rw_local = np.array([carry_l[0], carry_l[1], carry_l[2] - pelvis_z]), np.array([carry_r[0], carry_r[1], carry_r[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_place_crouch:
                u = smoothstep((t - t_walk_end) / (t_place_crouch - t_walk_end))
                pelvis_z = lerp(task.stand_pelvis_z, task.crouch_pelvis_z, u)
                lw_w, rw_w = lerp(carry_l, place_l, u), lerp(carry_r, place_r, u)
                lw_local, rw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z]), np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_release:
                u = smoothstep((t - t_place_crouch) / (t_release - t_place_crouch))
                pelvis_z = task.crouch_pelvis_z
                lw_w, rw_w = lerp(place_l, open_l, u), lerp(place_r, open_r, u)
                lw_local, rw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z]), np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local
                close_l = close_r = 0.65 * (1.0 - u)
            else:
                u = smoothstep((t - t_release) / (t_total - t_release))
                pelvis_z = lerp(task.crouch_pelvis_z, task.stand_pelvis_z, u)
                lw_w, rw_w = lerp(open_l, init_lw_w, u), lerp(open_r, init_rw_w, u)
                lw_local, rw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z]), np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local
        else:
            obj_center_z = task.pedestal_height + task.object_size[2] / 2.0
            flank_l = np.array([-task.bimanual_flank_x, obj_local[1] + task.bimanual_wrist_y, obj_center_z + task.bimanual_wrist_z])
            flank_r = np.array([+task.bimanual_flank_x, obj_local[1] + task.bimanual_wrist_y, obj_center_z + task.bimanual_wrist_z])
            sq_l = np.array([-task.bimanual_squeeze_x, obj_local[1] + task.bimanual_wrist_y, obj_center_z + task.bimanual_wrist_z])
            sq_r = np.array([+task.bimanual_squeeze_x, obj_local[1] + task.bimanual_wrist_y, obj_center_z + task.bimanual_wrist_z])
            carry_l = np.array([-task.bimanual_squeeze_x, 0.30, obj_center_z + 0.16])
            carry_r = np.array([+task.bimanual_squeeze_x, 0.30, obj_center_z + 0.16])
            place_z = task.dest_pedestal_height + task.object_size[2] / 2.0 + 0.025
            place_l = np.array([-task.bimanual_squeeze_x, dest_local[1] + task.bimanual_wrist_y, place_z + task.bimanual_wrist_z])
            place_r = np.array([+task.bimanual_squeeze_x, dest_local[1] + task.bimanual_wrist_y, place_z + task.bimanual_wrist_z])
            open_l = place_l + np.array([-0.10, -0.05, 0.06])
            open_r = place_r + np.array([+0.10, -0.05, 0.06])

            if t < t_settle:
                pass
            elif t < t_flank:
                u = smoothstep((t - t_settle) / (t_flank - t_settle))
                lw_w, rw_w = lerp(init_lw_w, flank_l, u), lerp(init_rw_w, flank_r, u)
                lw_local, rw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z]), np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = Rotation.from_quat(slerp_quat(init_lw_rot_local.as_quat(scalar_first=True), l_palm_inward_local.as_quat(scalar_first=True), u), scalar_first=True)
                rw_rot_local = Rotation.from_quat(slerp_quat(init_rw_rot_local.as_quat(scalar_first=True), r_palm_inward_local.as_quat(scalar_first=True), u), scalar_first=True)
            elif t < t_squeeze:
                u = smoothstep((t - t_flank) / (t_squeeze - t_flank))
                lw_w, rw_w = lerp(flank_l, sq_l, u), lerp(flank_r, sq_r, u)
                lw_local, rw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z]), np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local
                close_l = close_r = 0.65 * u
            elif t < t_lift:
                u = smoothstep((t - t_squeeze) / (t_lift - t_squeeze))
                lw_w, rw_w = lerp(sq_l, carry_l, u), lerp(sq_r, carry_r, u)
                lw_local, rw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z]), np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_turn2_end:
                lw_local, rw_local = np.array([carry_l[0], carry_l[1], carry_l[2] - pelvis_z]), np.array([carry_r[0], carry_r[1], carry_r[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_lower:
                u = smoothstep((t - t_turn2_end) / (t_lower - t_turn2_end))
                lw_w, rw_w = lerp(carry_l, place_l, u), lerp(carry_r, place_r, u)
                lw_local, rw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z]), np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_release:
                u = smoothstep((t - t_lower) / (t_release - t_lower))
                lw_w, rw_w = lerp(place_l, open_l, u), lerp(place_r, open_r, u)
                lw_local, rw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z]), np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local
                close_l = close_r = 0.65 * (1.0 - u)
            else:
                lw_local, rw_local = np.array([open_l[0], open_l[1], open_l[2] - pelvis_z]), np.array([open_r[0], open_r[1], open_r[2] - pelvis_z])
                lw_rot_local, rw_rot_local = l_palm_inward_local, r_palm_inward_local

        pelvis_world = np.array([root_xy[0], root_xy[1], pelvis_z], dtype=float)
        pos[pelvis_idx] = pelvis_world
        quat[pelvis_idx] = root_rot.as_quat(scalar_first=True)
        pos[lw_idx] = pelvis_world + cur_frame.apply(lw_local)
        pos[rw_idx] = pelvis_world + cur_frame.apply(rw_local)
        quat[lw_idx] = (cur_frame * lw_rot_local).as_quat(scalar_first=True)
        quat[rw_idx] = (cur_frame * rw_rot_local).as_quat(scalar_first=True)
        return pos, quat, close_l, close_r, mode

    root_corr = np.zeros(3)
    lw_corr = np.zeros(3)
    rw_corr = np.zeros(3)
    corridor_dir = walk_vec / (np.linalg.norm(walk_vec) + 1e-9)
    prev_cam_xy: np.ndarray | None = None
    prev_look: np.ndarray | None = None
    frames_written = 0

    total_steps = round(t_total / 0.02)
    writer = imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8, macro_block_size=16)
    try:
        for step in range(total_steps):
            t = step * 0.02
            pos, quat, close_l, close_r, mode = targets(t)
            rp = d.qpos[rootqa : rootqa + 3].copy()
            rr = Rotation.from_quat(d.qpos[rootqa + 3 : rootqa + 7], scalar_first=True)

            future = [targets(t + k * 0.02) for k in policy.metadata["future_idx"]]
            future_pos = np.array([x[0] for x in future])
            future_quat = np.array([x[1] for x in future])

            root_err = pos[pelvis_idx] - rp
            root_corr = np.clip(root_corr + 0.55 * root_err * 0.02, -0.12, 0.12)
            future_pos[:, pelvis_idx] += root_corr
            if t >= t_settle:
                rw_corr = np.clip(rw_corr + 0.65 * (pos[rw_idx] - d.xpos[rw_id]) * 0.02, -0.10, 0.10)
                lw_corr = np.clip(lw_corr + 0.65 * (pos[lw_idx] - d.xpos[lw_id]) * 0.02, -0.10, 0.10)
                future_pos[:, rw_idx] += rw_corr
                future_pos[:, lw_idx] += lw_corr

            local_pos = rr.inv().apply((future_pos - rp).reshape(-1, 3)).reshape(future_pos.shape)
            local_quat = (rr.inv() * Rotation.from_quat(future_quat.reshape(-1, 4), scalar_first=True)).as_quat(scalar_first=True).reshape(future_quat.shape)
            target, _ = policy.act(
                d.qpos[rootqa + 3 : rootqa + 7],
                d.qvel[rootva + 3 : rootva + 6],
                d.qpos[state.qadr],
                d.qvel[state.vadr],
                local_pos,
                local_quat,
                mode,
            )

            for _ in range(4):
                state.apply_pd(d, target)
                for name, j in fingers.items():
                    goal = close_r * RIGHT_HAND_CLOSED[name] if name in RIGHT_HAND_CLOSED else (close_l * LEFT_HAND_CLOSED[name] if name in LEFT_HAND_CLOSED else 0.0)
                    d.ctrl[actuators[j]] = np.clip(8.0 * (goal - d.qpos[m.jnt_qposadr[j]]) - 0.18 * d.qvel[m.jnt_dofadr[j]], -2.5, 2.5)
                mujoco.mj_step(m, d)

            if step % step_stride == 0:
                robot_xy = d.qpos[rootqa : rootqa + 2].copy()
                obj_pos = d.xpos[obj_id].copy()
                raw_look = np.array([
                    0.65 * robot_xy[0] + 0.35 * obj_pos[0],
                    0.65 * robot_xy[1] + 0.35 * obj_pos[1],
                    0.64 if task_kind == "ground_pick_5m" else 0.78,
                ])
                look_target = raw_look if prev_look is None else (0.85 * prev_look + 0.15 * raw_look)
                prev_look = look_target

                cam_xy = _pick_smooth_camera_xy(robot_xy, corridor_dir, preferred_side_sign, grid, prev_cam_xy)
                prev_cam_xy = cam_xy
                cam_pos = np.array([cam_xy[0], cam_xy[1], 1.50])
                d.cam_xpos[cam_id] = cam_pos
                d.cam_xmat[cam_id] = _lookat_xmat(cam_pos, look_target).ravel()

                warp_cam.update_kinematics(d)
                # Render RGB only (skip unused depth_context for 2x speedup!)
                warp_cam.mjw.refit_bvh(warp_cam.model, warp_cam.data, warp_cam.rgb_context)
                warp_cam.mjw.render(warp_cam.model, warp_cam.data, warp_cam.rgb_context)
                warp_cam.mjw.get_rgb(warp_cam.rgb_context, 0, warp_cam.rgb)
                rgb = np.rint(np.clip(warp_cam.rgb.numpy()[0], 0, 1) * 255).astype(np.uint8)
                writer.append_data(rgb)
                frames_written += 1
    finally:
        writer.close()

    elapsed = round(time.monotonic() - t0, 1)
    print(f"[{task_kind}/{scene_name}] Saved {video_path} ({frames_written} frames @ {fps} fps, {elapsed}s wall)", flush=True)
    return {"video": str(video_path), "frames": frames_written, "fps": fps, "wall_seconds": elapsed}


def main() -> None:
    vid_dir = ROOT / "reports/paper_experiments/videos"
    tmp_dir = ROOT / "outputs/qualitative_pdf/video_work"
    r1 = render_warp_video(
        "ground_pick_5m",
        "urban",
        ((2.56, 3.16), (7.76, 3.90)),
        vid_dir / "case1_urban_ground_pick_5m.mp4",
        tmp_dir / "case1_urban",
        preferred_side_sign=1.0,
    )
    r2 = render_warp_video(
        "bimanual_carry_5m",
        "coastal",
        ((5.25, 2.78), (9.80, 5.82)),
        vid_dir / "case2_coastal_bimanual_carry_5m.mp4",
        tmp_dir / "case2_coastal",
        preferred_side_sign=1.0,
    )
    print(json.dumps({"case1": r1, "case2": r2}, indent=2))


if __name__ == "__main__":
    main()
