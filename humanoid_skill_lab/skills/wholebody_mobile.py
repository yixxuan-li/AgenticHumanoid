"""Whole-body mobile manipulation skills: ground pick, bimanual carry, and bimanual handoff (>=5 m)."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from humanoid_skill_lab.provenance import ROOT
from scene_reconstruction.navigation import collision_grid, plan
from scene_reconstruction.scalebfm import RobotState, ScaleBFM, build_robot_scene


# Exact mirrored Dex3-1 closed joint targets (radians)
RIGHT_HAND_CLOSED = {
    "right_hand_thumb_0_joint": 0.0,
    "right_hand_thumb_1_joint": -0.80,
    "right_hand_thumb_2_joint": -1.50,
    "right_hand_middle_0_joint": 1.00,
    "right_hand_middle_1_joint": 1.20,
    "right_hand_index_0_joint": 1.00,
    "right_hand_index_1_joint": 1.20,
}

LEFT_HAND_CLOSED = {
    "left_hand_thumb_0_joint": 0.0,
    "left_hand_thumb_1_joint": 0.92,
    "left_hand_thumb_2_joint": 1.72,
    "left_hand_middle_0_joint": -1.00,
    "left_hand_middle_1_joint": -1.20,
    "left_hand_index_0_joint": -1.00,
    "left_hand_index_1_joint": -1.20,
}


def smoothstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def lerp(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    return a * (1.0 - u) + b * u


def slerp_quat(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    u = float(np.clip(u, 0.0, 1.0))
    if u <= 0.0:
        return q0.copy()
    if u >= 1.0:
        return q1.copy()
    r = Slerp([0.0, 1.0], Rotation.from_quat(np.array([q0, q1]), scalar_first=True))
    return r([u]).as_quat(scalar_first=True)[0]


@dataclass(frozen=True)
class MobileTaskSpec:
    task_kind: str  # "ground_pick_5m", "bimanual_carry_5m", "bimanual_handoff_5m"
    scene_dir: Path
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    walk_speed_m_s: float = 0.30
    crouch_pelvis_z: float = 0.46
    stand_pelvis_z: float = 0.76
    object_size: tuple[float, float, float] = (0.075, 0.065, 0.065)
    object_mass: float = 0.14
    pedestal_height: float = 0.0
    dest_pedestal_height: float = 0.0
    # Grasp offsets in local robot frame (x = right, y = forward, z = up)
    right_grasp_offset: tuple[float, float, float] = (0.0, -0.115, 0.055)
    left_grasp_offset: tuple[float, float, float] = (0.0, -0.115, 0.055)
    # Bimanual flank squeeze (half-width inward from center)
    bimanual_flank_x: float = 0.155
    bimanual_squeeze_x: float = 0.118
    bimanual_wrist_y: float = -0.05
    bimanual_wrist_z: float = 0.015


# Verified collision-free >= 5.2 m corridors in reconstructed 3D scenes
DEFAULT_CORRIDORS = {
    "coastal": ((13.40, 1.40), (15.10, 6.70)),   # ~5.57 m straight open floor
    "urban": ((1.40, 12.25), (6.90, 12.38)),     # ~5.50 m straight open floor
}


def default_spec(task_kind: str, scene_name: str = "coastal") -> MobileTaskSpec:
    scene_map = {
        "coastal": ROOT / "outputs/dex3_comparison_v2/scenes/coastal",
        "urban": ROOT / "outputs/dex3_comparison_v2/scenes/urban",
        "office": ROOT / "outputs/worldlabs_scene",
    }
    scene_dir = scene_map[scene_name]
    start_xy, end_xy = DEFAULT_CORRIDORS.get(scene_name, DEFAULT_CORRIDORS["coastal"])

    if task_kind == "ground_pick_5m":
        return MobileTaskSpec(
            task_kind=task_kind,
            scene_dir=scene_dir,
            start_xy=start_xy,
            end_xy=end_xy,
            walk_speed_m_s=0.28,
            crouch_pelvis_z=0.35,
            stand_pelvis_z=0.76,
            object_size=(0.22, 0.16, 0.28),
            object_mass=0.28,
            pedestal_height=0.0,
            dest_pedestal_height=0.0,
            bimanual_flank_x=0.22,
            bimanual_squeeze_x=0.125,
            bimanual_wrist_y=-0.130,
            bimanual_wrist_z=0.06,
        )
    if task_kind == "bimanual_carry_5m":
        return MobileTaskSpec(
            task_kind=task_kind,
            scene_dir=scene_dir,
            start_xy=start_xy,
            end_xy=end_xy,
            walk_speed_m_s=0.28,
            stand_pelvis_z=0.76,
            object_size=(0.22, 0.15, 0.15),
            object_mass=0.30,
            pedestal_height=0.68,
            dest_pedestal_height=0.68,
            bimanual_flank_x=0.22,
            bimanual_squeeze_x=0.135,
            bimanual_wrist_y=-0.130,
            bimanual_wrist_z=0.0,
        )
    if task_kind == "bimanual_handoff_5m":
        return MobileTaskSpec(
            task_kind=task_kind,
            scene_dir=scene_dir,
            start_xy=start_xy,
            end_xy=end_xy,
            walk_speed_m_s=0.32,
            stand_pelvis_z=0.76,
            object_size=(0.13, 0.044, 0.046),
            object_mass=0.075,
            pedestal_height=0.69,
            dest_pedestal_height=0.69,
            right_grasp_offset=(0.022, -0.132, 0.052),
            left_grasp_offset=(0.0, -0.132, 0.052),
        )
    raise ValueError(f"Unknown mobile manipulation task_kind: {task_kind!r}")


def _add_support_and_object(
    spec_xml: mujoco.MjSpec,
    task: MobileTaskSpec,
    start_frame_rot: Rotation,
    end_frame_rot: Rotation,
    obj_start_world: np.ndarray,
    dest_center_world: np.ndarray,
) -> None:
    """Attach realistic movable object, optional start/end stands, and drop-zone pad."""
    # Start pedestal if needed (e.g. bimanual carry / handoff)
    if task.task_kind == "bimanual_handoff_5m":
        # Single wide workbench at the far end of the 5.5+ m walk: right side = pickup, left side = cyan drop pad
        wb_center = (obj_start_world + dest_center_world) / 2.0
        b = spec_xml.worldbody.add_body(
            name="start_pedestal",
            pos=[float(wb_center[0]), float(wb_center[1]), float(task.pedestal_height / 2.0)],
            quat=end_frame_rot.as_quat(scalar_first=True).tolist(),
        )
        b.add_geom(
            name="start_pedestal_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.34, 0.22, float(task.pedestal_height / 2.0)],
            rgba=[0.56, 0.44, 0.32, 1.0],
            friction=[0.8, 0.005, 0.0001],
            group=2,
        )
    elif task.pedestal_height > 0.01:
        b = spec_xml.worldbody.add_body(
            name="start_pedestal",
            pos=[float(obj_start_world[0]), float(obj_start_world[1]), float(task.pedestal_height / 2.0)],
            quat=start_frame_rot.as_quat(scalar_first=True).tolist(),
        )
        b.add_geom(
            name="start_pedestal_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.24, 0.20, float(task.pedestal_height / 2.0)],
            rgba=[0.56, 0.44, 0.32, 1.0],
            friction=[0.8, 0.005, 0.0001],
            group=2,
        )

    # Destination pedestal or floor mat
    dest_z = task.dest_pedestal_height
    if dest_z > 0.01 and task.task_kind != "bimanual_handoff_5m":
        b_dst = spec_xml.worldbody.add_body(
            name="dest_pedestal",
            pos=[float(dest_center_world[0]), float(dest_center_world[1]), float(dest_z / 2.0)],
            quat=end_frame_rot.as_quat(scalar_first=True).tolist(),
        )
        b_dst.add_geom(
            name="dest_pedestal_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.28, 0.24, float(dest_z / 2.0)],
            rgba=[0.48, 0.42, 0.36, 1.0],
            friction=[0.8, 0.005, 0.0001],
            group=2,
        )
    # Visible cyan drop-zone pad on top of floor or dest pedestal
    pad_body = spec_xml.worldbody.add_body(
        name="dest_pad",
        pos=[float(dest_center_world[0]), float(dest_center_world[1]), float(dest_z + 0.004)],
        quat=end_frame_rot.as_quat(scalar_first=True).tolist(),
    )
    pad_xy = (0.14, 0.14) if task.task_kind == "bimanual_handoff_5m" else (0.22, 0.20)
    pad_body.add_geom(
        name="dest_pad_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[pad_xy[0], pad_xy[1], 0.004],
        rgba=[0.08, 0.78, 0.82, 1.0],
        friction=[0.9, 0.005, 0.0001],
        group=2,
    )

    # Target movable object (freejoint, real mass & friction, zero weld)
    sx, sy, sz = task.object_size
    obj_body = spec_xml.worldbody.add_body(
        name="task_object",
        pos=[float(obj_start_world[0]), float(obj_start_world[1]), float(task.pedestal_height + sz / 2.0 + 0.001)],
        quat=start_frame_rot.as_quat(scalar_first=True).tolist(),
    )
    obj_body.add_freejoint(name="task_object_free")
    rgba = [0.84, 0.28, 0.14, 1.0] if task.task_kind == "bimanual_carry_5m" else [0.16, 0.68, 0.28, 1.0]
    obj_body.add_geom(
        name="task_object_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[sx / 2.0, sy / 2.0, sz / 2.0],
        mass=task.object_mass,
        rgba=rgba,
        friction=[1.15, 0.015, 0.001],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        solref=[0.008, 1.0],
        group=2,
    )


def run_mobile_manipulation(
    task: MobileTaskSpec,
    out_dir: Path,
    *,
    device: str = "cuda",
    video: bool = False,
    checkpoint_dir: Path = ROOT / "checkpoints",
) -> dict[str, Any]:
    """Execute a whole-body mobile manipulation episode in MuJoCo with ScaleBFM."""
    wall_t0 = time.monotonic()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_xml = task.scene_dir / "scene.xml"
    manifest = json.loads((task.scene_dir / "manifest.json").read_text())

    # Plan collision-free path from start_xy to end_xy using actual scene colliders
    sm = mujoco.MjModel.from_xml_path(str(scene_xml))
    sd = mujoco.MjData(sm)
    mujoco.mj_forward(sm, sd)
    grid = collision_grid(sm, sd, manifest["dimensions"], radius=0.35)
    path = plan(grid, list(task.start_xy), list(task.end_xy))
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    planned_path_length = float(arc[-1])

    # Local frame: robot faces along initial walk direction for ground_pick_5m,
    # or faces perpendicular (-90 deg) toward side-mounted pedestals for bimanual tasks
    # so the 5+ m walking corridor is 100% unobstructed by start/end pedestals.
    walk_vec = path[-1] - path[0]
    corridor_yaw = math.atan2(float(walk_vec[1]), float(walk_vec[0]))
    end_corridor_yaw = math.atan2(float(path[-1, 1] - path[-2, 1]), float(path[-1, 0] - path[-2, 0]))
    use_side_pedestals = task.task_kind == "bimanual_carry_5m"
    walk_first_handoff = task.task_kind == "bimanual_handoff_5m"
    start_yaw = corridor_yaw - math.pi / 2.0 if use_side_pedestals else corridor_yaw
    end_yaw = end_corridor_yaw - math.pi / 2.0 if (use_side_pedestals or walk_first_handoff) else end_corridor_yaw
    start_frame = Rotation.from_euler("z", start_yaw - math.pi / 2.0)
    end_frame = Rotation.from_euler("z", end_yaw - math.pi / 2.0)

    # Place object right in front of robot at start, and destination right in front of robot at end
    if task.task_kind == "ground_pick_5m":
        obj_local = np.array([0.0, 0.42, 0.0])
        dest_local = np.array([0.0, 0.36, 0.0])
    elif task.task_kind == "bimanual_carry_5m":
        obj_local = np.array([0.0, 0.43, 0.0])
        dest_local = np.array([0.0, 0.43, 0.0])
    else:  # bimanual_handoff_5m: walk >= 5 m to workbench, pick on right (+0.14), handoff to left, place on left (-0.14)
        obj_local = np.array([0.13, 0.44, 0.0])
        dest_local = np.array([-0.14, 0.44, 0.0])

    start_root_xy = np.array(path[0], dtype=float)
    end_root_xy = np.array(path[-1], dtype=float)
    if walk_first_handoff:
        obj_start_world = np.r_[end_root_xy, 0.0] + end_frame.apply(obj_local)
    else:
        obj_start_world = np.r_[start_root_xy, 0.0] + start_frame.apply(obj_local)
    dest_center_world = np.r_[end_root_xy, 0.0] + end_frame.apply(dest_local)

    source = ROOT / "vendor/ScaleBFM"
    robot_dir = source / "ScaleBridge/scalebridge/data/robot/g1_29dof"
    robot_xml = robot_dir / "g1_29dof_dex3.xml"
    fk_robot_xml = robot_dir / "g1_29dof.xml"

    def configure(spec_xml):
        _add_support_and_object(
            spec_xml,
            task,
            start_frame,
            end_frame,
            obj_start_world,
            dest_center_world,
        )

    m = build_robot_scene(
        robot_xml,
        scene_xml,
        out_dir / "scene_composed.xml",
        head_camera=False,
        configure=configure,
        realistic_robot=True,
    )
    d = mujoco.MjData(m)
    policy = ScaleBFM(
        source,
        checkpoint_dir / "scalebfm_m.pt",
        checkpoint_dir / "scalebfm_m_metadata.json",
        fk_robot_xml,
        out_dir / "bfm",
        device=device,
    )
    state = RobotState(m, policy.metadata)

    # Set initial robot pose
    rootqa, rootva = state.root_qadr, state.root_vadr
    d.qpos[state.qadr] = policy.metadata["default_dof_pos"]
    d.qpos[rootqa : rootqa + 3] = [start_root_xy[0], start_root_xy[1], task.stand_pelvis_z]
    d.qpos[rootqa + 3 : rootqa + 7] = Rotation.from_euler("z", start_yaw).as_quat(scalar_first=True)

    # Index fingers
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
    obj_geom_id = m.geom("task_object_geom").id
    dest_pad_geom_id = m.geom("dest_pad_geom").id

    # Nominal wrist orientations in local robot frame (+X right, +Y forward, +Z up)
    # Verified via MuJoCo FK: wrist +X = fingers, right palm normal = +Y_w, left palm normal = -Y_w.
    # Right palm facing down (-Z), fingers forward (+Y)
    r_palm_down_local = Rotation.from_matrix(np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]))
    # Left palm facing down (-Z), fingers forward (+Y)
    l_palm_down_local = Rotation.from_matrix(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]))
    # Left palm facing up (+Z), fingers forward (+Y) for cradling mid-air handoff from underneath
    l_palm_up_local = Rotation.from_matrix(np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]))
    # Bimanual inward-facing palms: fingers forward (+Y), right palm normal (+Y_w) -> -X (left),
    # left palm normal (-Y_w) -> +X (right). Both use R_z(+pi/2) with det=+1!
    r_palm_inward_local = Rotation.from_matrix(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))
    l_palm_inward_local = Rotation.from_matrix(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))

    # Store resting local offsets of wrists relative to pelvis at start
    init_root_pos = initial_pos[pelvis_idx].copy()
    init_lw_local = start_frame.inv().apply(initial_pos[lw_idx] - init_root_pos)
    init_rw_local = start_frame.inv().apply(initial_pos[rw_idx] - init_root_pos)
    init_lw_rot_local = start_frame.inv() * Rotation.from_quat(initial_quat[lw_idx], scalar_first=True)
    init_rw_rot_local = start_frame.inv() * Rotation.from_quat(initial_quat[rw_idx], scalar_first=True)

    # Phase schedule (seconds)
    walk_duration = planned_path_length / task.walk_speed_m_s
    turn_dur = 3.5 if (use_side_pedestals or walk_first_handoff) else 0.0
    if task.task_kind == "ground_pick_5m":
        # 0-2: settle, 2-6: crouch & reach pre-grasp, 6-8.5: descend to floor object,
        # 8.5-10.5: close right hand, 10.5-14.5: stand up lifting object,
        # 14.5-(14.5+walk): walk >= 5m, then crouch & place (4s), release (1.5s), stand (3s)
        t_settle = 2.0
        t_crouch = 6.0
        t_descend = 8.5
        t_close = 10.5
        t_stand = 14.5
        t_turn1_end = t_stand
        t_walk_start = t_turn1_end
        t_walk_end = t_walk_start + walk_duration
        t_turn2_end = t_walk_end
        t_place_crouch = t_turn2_end + 4.0
        t_release = t_place_crouch + 1.5
        t_total = t_release + 3.0
    elif task.task_kind == "bimanual_carry_5m":
        # 0-2: settle, 2-5.5: flank both wrists wide, 5.5-8.0: squeeze inward + close both hands,
        # 8.0-10.5: lift box bimanually, 10.5-13.3: turn 90 deg into corridor,
        # walk >= 5m carrying with both hands, turn -90 deg to dest pedestal, lower, release, retract
        t_settle = 2.0
        t_flank = 5.5
        t_squeeze = 8.0
        t_lift = 10.5
        t_turn1_end = t_lift + turn_dur
        t_walk_start = t_turn1_end
        t_walk_end = t_walk_start + walk_duration
        t_turn2_end = t_walk_end + turn_dur
        t_lower = t_turn2_end + 3.0
        t_release = t_lower + 1.5
        t_total = t_release + 2.0
    else:  # bimanual_handoff_5m: walk >= 5 m -> turn 90 deg to workbench -> right pick -> mid-air R->L handoff -> left place
        t_settle = 1.5
        t_walk_start = t_settle
        t_walk_end = t_walk_start + walk_duration
        t_turn2_end = t_walk_end + turn_dur
        t_wb_settle = t_turn2_end + 1.0
        t_r_pre = t_wb_settle + 3.0
        t_r_desc = t_r_pre + 2.0
        t_r_close = t_r_desc + 2.0
        t_r_lift = t_r_close + 2.0
        t_midline = t_r_lift + 2.0
        t_l_approach = t_midline + 2.5
        t_l_close = t_l_approach + 2.0
        t_r_open = t_l_close + 1.2
        t_r_retract = t_r_open + 1.2
        t_lower = t_r_retract + 2.0
        t_release = t_lower + 1.5
        t_total = t_release + 1.5

    def path_pose(s: float) -> tuple[np.ndarray, float]:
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

    handoff_r_grasp_override: list[np.ndarray | None] = [None]
    handoff_l_mid_override: list[np.ndarray | None] = [None]

    # Compute targets at time t in world coordinates (mode 2 = VR-3: pelvis + both wrists)
    def targets(t: float) -> tuple[np.ndarray, np.ndarray, float, float, int]:
        pos = initial_pos.copy()
        quat = initial_quat.copy()

        # Determine walk progress and yaw (including smooth 90-deg turns for side-mounted pedestals)
        if t <= t_walk_start:
            s = 0.0
            root_xy, walk_yaw0 = path_pose(0.0)
            if use_side_pedestals and t > (t_turn1_end - turn_dur):
                u_turn = smoothstep((t - (t_turn1_end - turn_dur)) / turn_dur)
                cur_yaw = lerp(start_yaw, walk_yaw0, u_turn)
            else:
                cur_yaw = start_yaw
        elif t >= t_walk_end:
            s = planned_path_length
            root_xy, walk_yaw1 = path_pose(planned_path_length)
            if (use_side_pedestals or walk_first_handoff) and t < t_turn2_end:
                u_turn = smoothstep((t - t_walk_end) / turn_dur)
                cur_yaw = lerp(walk_yaw1, end_yaw, u_turn)
            elif use_side_pedestals or walk_first_handoff:
                cur_yaw = end_yaw
            else:
                cur_yaw = walk_yaw1
        else:
            s = (t - t_walk_start) * task.walk_speed_m_s
            root_xy, cur_yaw = path_pose(s)
        cur_frame = Rotation.from_euler("z", cur_yaw - math.pi / 2.0)
        root_rot = Rotation.from_euler("z", cur_yaw)

        pelvis_z = task.stand_pelvis_z
        close_l = 0.0
        close_r = 0.0
        lw_local = init_lw_local.copy()
        rw_local = init_rw_local.copy()
        lw_rot_local = init_lw_rot_local
        rw_rot_local = init_rw_rot_local
        mode = 0 if t < t_settle else 2

        if task.task_kind == "ground_pick_5m":
            # Whole-body squat bimanual floor pick -> stand up -> walk >= 5 m -> squat & place on floor drop-zone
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
            init_lw_w = np.array([init_lw_local[0], init_lw_local[1], init_root_pos[2] + init_lw_local[2]])
            init_rw_w = np.array([init_rw_local[0], init_rw_local[1], init_root_pos[2] + init_rw_local[2]])

            if t < t_settle:
                pass
            elif t < t_crouch:
                u = smoothstep((t - t_settle) / (t_crouch - t_settle))
                pelvis_z = lerp(task.stand_pelvis_z, task.crouch_pelvis_z, u)
                lw_w = lerp(init_lw_w, flank_l, u)
                rw_w = lerp(init_rw_w, flank_r, u)
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = Rotation.from_quat(slerp_quat(init_lw_rot_local.as_quat(scalar_first=True), l_palm_inward_local.as_quat(scalar_first=True), u), scalar_first=True)
                rw_rot_local = Rotation.from_quat(slerp_quat(init_rw_rot_local.as_quat(scalar_first=True), r_palm_inward_local.as_quat(scalar_first=True), u), scalar_first=True)
            elif t < t_descend:
                u = smoothstep((t - t_crouch) / (t_descend - t_crouch))
                pelvis_z = task.crouch_pelvis_z
                lw_w = lerp(flank_l, sq_l, u)
                rw_w = lerp(flank_r, sq_r, u)
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local
                close_l = close_r = 0.65 * u
            elif t < t_close:
                pelvis_z = task.crouch_pelvis_z
                lw_local = np.array([sq_l[0], sq_l[1], sq_l[2] - pelvis_z])
                rw_local = np.array([sq_r[0], sq_r[1], sq_r[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_stand:
                u = smoothstep((t - t_close) / (t_stand - t_close))
                pelvis_z = lerp(task.crouch_pelvis_z, task.stand_pelvis_z, u)
                lw_w = lerp(sq_l, carry_l, u)
                rw_w = lerp(sq_r, carry_r, u)
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_walk_end:
                pelvis_z = task.stand_pelvis_z
                lw_local = np.array([carry_l[0], carry_l[1], carry_l[2] - pelvis_z])
                rw_local = np.array([carry_r[0], carry_r[1], carry_r[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_place_crouch:
                u = smoothstep((t - t_walk_end) / (t_place_crouch - t_walk_end))
                pelvis_z = lerp(task.stand_pelvis_z, task.crouch_pelvis_z, u)
                lw_w = lerp(carry_l, place_l, u)
                rw_w = lerp(carry_r, place_r, u)
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_release:
                u = smoothstep((t - t_place_crouch) / (t_release - t_place_crouch))
                pelvis_z = task.crouch_pelvis_z
                lw_w = lerp(place_l, open_l, u)
                rw_w = lerp(place_r, open_r, u)
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local
                close_l = close_r = 0.65 * (1.0 - u)
            else:
                u = smoothstep((t - t_release) / (t_total - t_release))
                pelvis_z = lerp(task.crouch_pelvis_z, task.stand_pelvis_z, u)
                lw_w = lerp(open_l, init_lw_w, u)
                rw_w = lerp(open_r, init_rw_w, u)
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local
                close_l = close_r = 0.0

        elif task.task_kind == "bimanual_carry_5m":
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
                lw_w = lerp(np.array([init_lw_local[0], init_lw_local[1], init_root_pos[2] + init_lw_local[2]]), flank_l, u)
                rw_w = lerp(np.array([init_rw_local[0], init_rw_local[1], init_root_pos[2] + init_rw_local[2]]), flank_r, u)
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = Rotation.from_quat(slerp_quat(init_lw_rot_local.as_quat(scalar_first=True), l_palm_inward_local.as_quat(scalar_first=True), u), scalar_first=True)
                rw_rot_local = Rotation.from_quat(slerp_quat(init_rw_rot_local.as_quat(scalar_first=True), r_palm_inward_local.as_quat(scalar_first=True), u), scalar_first=True)
            elif t < t_squeeze:
                u = smoothstep((t - t_flank) / (t_squeeze - t_flank))
                lw_w = lerp(flank_l, sq_l, u)
                rw_w = lerp(flank_r, sq_r, u)
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local
                close_l = close_r = 0.65 * u
            elif t < t_lift:
                u = smoothstep((t - t_squeeze) / (t_lift - t_squeeze))
                lw_w = lerp(sq_l, carry_l, u)
                rw_w = lerp(sq_r, carry_r, u)
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_turn2_end:
                lw_local = np.array([carry_l[0], carry_l[1], carry_l[2] - pelvis_z])
                rw_local = np.array([carry_r[0], carry_r[1], carry_r[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_lower:
                u = smoothstep((t - t_turn2_end) / (t_lower - t_turn2_end))
                lw_w = lerp(carry_l, place_l, u)
                rw_w = lerp(carry_r, place_r, u)
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local
                close_l = close_r = 0.65
            elif t < t_release:
                u = smoothstep((t - t_lower) / (t_release - t_lower))
                lw_w = lerp(place_l, open_l, u)
                rw_w = lerp(place_r, open_r, u)
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local
                close_l = close_r = 0.65 * (1.0 - u)
            else:
                lw_local = np.array([open_l[0], open_l[1], open_l[2] - pelvis_z])
                rw_local = np.array([open_r[0], open_r[1], open_r[2] - pelvis_z])
                lw_rot_local = l_palm_inward_local
                rw_rot_local = r_palm_inward_local

        else:  # bimanual_handoff_5m
            obj_z = task.pedestal_height + task.object_size[2] / 2.0
            r_grasp = (
                handoff_r_grasp_override[0]
                if handoff_r_grasp_override[0] is not None
                else np.array([obj_local[0] + task.right_grasp_offset[0], obj_local[1] + task.right_grasp_offset[1], obj_z + task.right_grasp_offset[2]])
            )
            r_pre = r_grasp + np.array([0.0, 0.0, 0.12])
            # Midline handoff: right hand holds object from TOP (palm down),
            # left hand lifts clear of workbench edge first, then cradles from UNDERNEATH (palm UP)!
            r_mid = np.array([0.0, r_grasp[1] - 0.06, 1.00])
            l_mid = handoff_l_mid_override[0] if handoff_l_mid_override[0] is not None else np.array([0.0, r_mid[1], 0.840])
            l_pre_mid = np.array([-0.24, 0.02, 0.84])
            r_retract = np.array([0.18, r_mid[1] - 0.04, 1.06])
            l_place = np.array([dest_local[0] - 0.04, dest_local[1] - 0.125, obj_z + 0.025])
            l_done = l_place + np.array([-0.08, -0.06, 0.12])

            init_lw_w = np.array([init_lw_local[0], init_lw_local[1], init_root_pos[2] + init_lw_local[2]])
            init_rw_w = np.array([init_rw_local[0], init_rw_local[1], init_root_pos[2] + init_rw_local[2]])

            if t < t_wb_settle:
                # Walking >= 5 m and turning to face workbench: use Pelvis-1 mode (mode 0) for crisp locomotion!
                mode = 0
            elif t < t_r_pre:
                u = smoothstep((t - t_wb_settle) / (t_r_pre - t_wb_settle))
                rw_w = lerp(init_rw_w, r_pre, u)
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                rw_rot_local = Rotation.from_quat(slerp_quat(init_rw_rot_local.as_quat(scalar_first=True), r_palm_down_local.as_quat(scalar_first=True), u), scalar_first=True)
            elif t < t_r_desc:
                u = smoothstep((t - t_r_pre) / (t_r_desc - t_r_pre))
                rw_w = lerp(r_pre, r_grasp, u)
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                rw_rot_local = r_palm_down_local
            elif t < t_r_close:
                u = smoothstep((t - t_r_desc) / (t_r_close - t_r_desc))
                lw_w = lerp(init_lw_w, np.array([-0.26, 0.00, 0.86]), u)
                rw_local = np.array([r_grasp[0], r_grasp[1], r_grasp[2] - pelvis_z])
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_rot_local = r_palm_down_local
                lw_rot_local = Rotation.from_quat(slerp_quat(init_lw_rot_local.as_quat(scalar_first=True), l_palm_up_local.as_quat(scalar_first=True), u), scalar_first=True)
                close_r = u
            elif t < t_r_lift:
                u = smoothstep((t - t_r_close) / (t_r_lift - t_r_close))
                rw_w = lerp(r_grasp, r_grasp + np.array([0.0, 0.0, 0.16]), u)
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_local = np.array([-0.26, 0.00, 0.86 - pelvis_z])
                rw_rot_local = r_palm_down_local
                lw_rot_local = l_palm_up_local
                close_r = 1.0
            elif t < t_midline:
                u = smoothstep((t - t_r_lift) / (t_midline - t_r_lift))
                rw_w = lerp(r_grasp + np.array([0.0, 0.0, 0.16]), r_mid, u)
                lw_w = lerp(np.array([-0.26, 0.02, 0.86]), l_pre_mid, u)
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_rot_local = r_palm_down_local
                lw_rot_local = l_palm_up_local
                close_r = 1.0
            elif t < t_l_approach:
                u = smoothstep((t - t_midline) / (t_l_approach - t_midline))
                lw_w = lerp(l_pre_mid, l_mid, u)
                rw_local = np.array([r_mid[0], r_mid[1], r_mid[2] - pelvis_z])
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_rot_local = r_palm_down_local
                lw_rot_local = l_palm_up_local
                close_r = 1.0
            elif t < t_l_close:
                u = smoothstep((t - t_l_approach) / (t_l_close - t_l_approach))
                rw_local = np.array([r_mid[0], r_mid[1], r_mid[2] - pelvis_z])
                lw_local = np.array([l_mid[0], l_mid[1], l_mid[2] - pelvis_z])
                rw_rot_local = r_palm_down_local
                lw_rot_local = l_palm_up_local
                close_r = 1.0
                close_l = u
            elif t < t_r_open:
                u = smoothstep((t - t_l_close) / (t_r_open - t_l_close))
                rw_local = np.array([r_mid[0], r_mid[1], r_mid[2] - pelvis_z])
                lw_local = np.array([l_mid[0], l_mid[1], l_mid[2] - pelvis_z])
                rw_rot_local = r_palm_down_local
                lw_rot_local = l_palm_up_local
                close_r = 1.0 - u
                close_l = 1.0
            elif t < t_r_retract:
                u = smoothstep((t - t_r_open) / (t_r_retract - t_r_open))
                rw_w = lerp(r_mid, r_retract, u)
                rw_local = np.array([rw_w[0], rw_w[1], rw_w[2] - pelvis_z])
                lw_local = np.array([l_mid[0], l_mid[1], l_mid[2] - pelvis_z])
                rw_rot_local = r_palm_down_local
                lw_rot_local = l_palm_up_local
                close_r = 0.0
                close_l = 1.0
            elif t < t_lower:
                u = smoothstep((t - t_r_retract) / (t_lower - t_r_retract))
                lw_w = lerp(l_mid, l_place, u)
                rw_local = np.array([r_retract[0], r_retract[1], r_retract[2] - pelvis_z])
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_rot_local = r_palm_down_local
                lw_rot_local = l_palm_up_local
                close_r = 0.0
                close_l = 1.0
            elif t < t_release:
                u = smoothstep((t - t_lower) / (t_release - t_lower))
                rw_local = np.array([r_retract[0], r_retract[1], r_retract[2] - pelvis_z])
                lw_local = np.array([l_place[0], l_place[1], l_place[2] - pelvis_z])
                rw_rot_local = r_palm_down_local
                lw_rot_local = Rotation.from_quat(slerp_quat(l_palm_up_local.as_quat(scalar_first=True), l_palm_inward_local.as_quat(scalar_first=True), u), scalar_first=True)
                close_l = 1.0 - u
            else:
                u = smoothstep((t - t_release) / (t_total - t_release))
                lw_w = lerp(l_place, l_done, u)
                rw_local = np.array([r_retract[0], r_retract[1], r_retract[2] - pelvis_z])
                lw_local = np.array([lw_w[0], lw_w[1], lw_w[2] - pelvis_z])
                rw_rot_local = r_palm_down_local
                lw_rot_local = l_palm_inward_local

        # Assemble world positions & orientations for pelvis + both wrists
        pelvis_world = np.array([root_xy[0], root_xy[1], pelvis_z], dtype=float)
        pos[pelvis_idx] = pelvis_world
        quat[pelvis_idx] = root_rot.as_quat(scalar_first=True)
        pos[lw_idx] = pelvis_world + cur_frame.apply(lw_local)
        pos[rw_idx] = pelvis_world + cur_frame.apply(rw_local)
        quat[lw_idx] = (cur_frame * lw_rot_local).as_quat(scalar_first=True)
        quat[rw_idx] = (cur_frame * rw_rot_local).as_quat(scalar_first=True)
        return pos, quat, close_l, close_r, mode

    # Optional renderer
    renderer = mujoco.Renderer(m, height=600, width=800) if video else None
    frames = []

    root_corr = np.zeros(3)
    lw_corr = np.zeros(3)
    rw_corr = np.zeros(3)
    force = np.zeros(6)

    # Telemetry
    fall = False
    min_pelvis_z = 99.0
    max_pelvis_z_after_crouch = 0.0
    max_obj_z = 0.0
    min_obj_z_during_walk = 99.0
    right_contact_frames = 0
    left_contact_frames = 0
    bilateral_contact_frames = 0
    bilateral_walk_frames = 0
    walk_total_frames = 0
    left_only_airborne_frames = 0
    dest_contact_frames = 0
    init_obj_pos = d.xpos[obj_id].copy()
    init_pelvis_pos = d.qpos[rootqa : rootqa + 3].copy()

    total_steps = round(t_total / 0.02)
    for step in range(total_steps):
        t = step * 0.02
        if task.task_kind == "bimanual_handoff_5m" and handoff_r_grasp_override[0] is None and t >= t_wb_settle:
            cur_obj_local = end_frame.inv().apply(d.xpos[obj_id] - np.array([end_root_xy[0], end_root_xy[1], 0.0]))
            handoff_r_grasp_override[0] = np.array([
                cur_obj_local[0] + task.right_grasp_offset[0],
                cur_obj_local[1] + task.right_grasp_offset[1],
                cur_obj_local[2] + task.right_grasp_offset[2],
            ])
        if task.task_kind == "bimanual_handoff_5m" and handoff_l_mid_override[0] is None and t >= t_midline:
            cur_obj_local = end_frame.inv().apply(d.xpos[obj_id] - np.array([end_root_xy[0], end_root_xy[1], 0.0]))
            handoff_l_mid_override[0] = np.array([
                cur_obj_local[0],
                cur_obj_local[1] - 0.132,
                cur_obj_local[2] - 0.046,
            ])
        pos, quat, close_l, close_r, mode = targets(t)
        rp = d.qpos[rootqa : rootqa + 3].copy()
        rr = Rotation.from_quat(d.qpos[rootqa + 3 : rootqa + 7], scalar_first=True)

        future = [targets(t + k * 0.02) for k in policy.metadata["future_idx"]]
        future_pos = np.array([x[0] for x in future])
        future_quat = np.array([x[1] for x in future])

        # Gentle integral pose servoing on pelvis and active wrists
        root_err = pos[pelvis_idx] - rp
        root_corr = np.clip(root_corr + 0.55 * root_err * 0.02, -0.12, 0.12)
        future_pos[:, pelvis_idx] += root_corr

        if t >= (t_wb_settle if walk_first_handoff else t_settle):
            rw_err = pos[rw_idx] - d.xpos[rw_id]
            lw_err = pos[lw_idx] - d.xpos[lw_id]
            rw_corr = np.clip(rw_corr + 0.65 * rw_err * 0.02, -0.10, 0.10)
            lw_corr = np.clip(lw_corr + 0.65 * lw_err * 0.02, -0.10, 0.10)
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

        step_r_contact = False
        step_l_contact = False
        step_dest_contact = False
        for _ in range(4):
            state.apply_pd(d, target)
            for name, j in fingers.items():
                if name in RIGHT_HAND_CLOSED:
                    goal = close_r * RIGHT_HAND_CLOSED[name]
                elif name in LEFT_HAND_CLOSED:
                    goal = close_l * LEFT_HAND_CLOSED[name]
                else:
                    goal = 0.0
                d.ctrl[actuators[j]] = np.clip(
                    8.0 * (goal - d.qpos[m.jnt_qposadr[j]]) - 0.18 * d.qvel[m.jnt_dofadr[j]],
                    -2.5,
                    2.5,
                )
            mujoco.mj_step(m, d)
            for ci in range(d.ncon):
                c = d.contact[ci]
                b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                if obj_id in (b1, b2):
                    other_b = b2 if b1 == obj_id else b1
                    other_g = int(c.geom2) if b1 == obj_id else int(c.geom1)
                    other_name = m.body(other_b).name or ""
                    mujoco.mj_contactForce(m, d, ci, force)
                    if force[0] > 0.05:
                        if other_name.startswith("right_hand_"):
                            step_r_contact = True
                        elif other_name.startswith("left_hand_"):
                            step_l_contact = True
                        if other_g == dest_pad_geom_id:
                            step_dest_contact = True

        # Telemetry checks
        pz = float(d.qpos[rootqa + 2])
        upright = float(d.xmat[m.body("pelvis").id].reshape(3, 3)[2, 2])
        min_pelvis_z = min(min_pelvis_z, pz)
        if t >= t_walk_start:
            max_pelvis_z_after_crouch = max(max_pelvis_z_after_crouch, pz)
        # During deliberate crouch, pelvis goes down to ~0.43-0.46 m; fall is upright < 0.50 or pz < 0.28 (or < 0.42 during walk)
        if upright < 0.50 or pz < 0.28 or (t_walk_start <= t <= t_walk_end and pz < 0.42):
            fall = True

        oz = float(d.xpos[obj_id][2])
        max_obj_z = max(max_obj_z, oz)
        if step_r_contact:
            right_contact_frames += 1
        if step_l_contact:
            left_contact_frames += 1
        if step_r_contact and step_l_contact:
            bilateral_contact_frames += 1
        if step_dest_contact:
            dest_contact_frames += 1
        if t_walk_start <= t <= t_walk_end:
            walk_total_frames += 1
            min_obj_z_during_walk = min(min_obj_z_during_walk, oz)
            if step_r_contact and step_l_contact:
                bilateral_walk_frames += 1
        if task.task_kind == "bimanual_handoff_5m" and t >= t_r_open and t <= t_release:
            if step_l_contact and not step_r_contact and oz > 0.65:
                left_only_airborne_frames += 1

        if video and step % 4 == 0:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [float(d.qpos[rootqa]), float(d.qpos[rootqa + 1]), 0.65]
            cam.distance = 2.6
            cam.elevation = -22.0
            cam.azimuth = math.degrees(start_yaw) - 125.0
            opt = mujoco.MjvOption()
            opt.geomgroup[:] = 1
            renderer.update_scene(d, camera=cam, scene_option=opt)
            frames.append(renderer.render().copy())

        if fall:
            break

    if video and frames:
        import imageio.v2 as imageio
        imageio.mimsave(out_dir / "rollout.mp4", frames, fps=12)
        # Save 4 evenly spaced keyframes for visual inspection
        for k_idx, frac in enumerate((0.08, 0.30, 0.62, 0.96)):
            fi = min(len(frames) - 1, int(frac * len(frames)))
            imageio.imwrite(out_dir / f"keyframe_{k_idx}.png", frames[fi])

    final_pelvis = d.qpos[rootqa : rootqa + 3].copy()
    final_obj = d.xpos[obj_id].copy()
    robot_travel_m = float(np.linalg.norm(final_pelvis[:2] - init_pelvis_pos[:2]))
    obj_travel_m = float(np.linalg.norm(final_obj[:2] - init_obj_pos[:2]))
    dest_xy_err_m = float(np.linalg.norm(final_obj[:2] - dest_center_world[:2]))

    # Evaluate strict task-specific gates
    gates: dict[str, bool] = {
        "no_fall": not fall,
        "robot_travel_ge_5m": robot_travel_m >= 5.0,
        "destination_xy_ok": dest_xy_err_m <= 0.30,
    }
    if task.task_kind == "ground_pick_5m":
        gates["object_travel_ge_5m"] = obj_travel_m >= 5.0
        gates["crouch_reached"] = min_pelvis_z <= 0.56
        gates["stood_back_up"] = max_pelvis_z_after_crouch >= 0.68
        gates["right_grasp_contact"] = right_contact_frames >= 25
        gates["held_during_walk"] = min_obj_z_during_walk >= 0.30
    elif task.task_kind == "bimanual_carry_5m":
        gates["object_travel_ge_5m"] = obj_travel_m >= 5.0
        gates["bilateral_grasp_contact"] = bilateral_contact_frames >= 30
        gates["bimanual_walk_contact"] = bilateral_walk_frames >= max(20, int(0.35 * max(walk_total_frames, 1)))
        gates["held_during_walk"] = min_obj_z_during_walk >= 0.45
    else:  # bimanual_handoff_5m: walk >= 5 m -> right pick -> mid-air R->L handoff -> left place across workbench
        gates["right_pick_contact"] = right_contact_frames >= 25
        gates["bilateral_handoff_overlap"] = bilateral_contact_frames >= 10
        gates["left_takeover_airborne"] = left_only_airborne_frames >= 20
        gates["handoff_transfer_dist_ok"] = obj_travel_m >= 0.18
        gates["dest_pad_contact"] = dest_contact_frames >= 10

    success = all(gates.values())
    first_failed_gate = next((k for k, v in gates.items() if not v), None)

    metrics = {
        "task_kind": task.task_kind,
        "scene": task.scene_dir.name,
        "success": success,
        "first_failed_gate": first_failed_gate,
        "gates": gates,
        "planned_path_length_m": round(planned_path_length, 3),
        "robot_travel_m": round(robot_travel_m, 3),
        "object_travel_m": round(obj_travel_m, 3),
        "destination_xy_err_m": round(dest_xy_err_m, 3),
        "fall_detected": fall,
        "min_pelvis_z_m": round(min_pelvis_z, 3),
        "max_pelvis_z_after_crouch_m": round(max_pelvis_z_after_crouch, 3),
        "max_obj_z_m": round(max_obj_z, 3),
        "min_obj_z_during_walk_m": round(min_obj_z_during_walk, 3) if min_obj_z_during_walk < 50 else None,
        "right_contact_frames": right_contact_frames,
        "left_contact_frames": left_contact_frames,
        "bilateral_contact_frames": bilateral_contact_frames,
        "bilateral_walk_frames": bilateral_walk_frames,
        "walk_total_frames": walk_total_frames,
        "left_only_airborne_frames": left_only_airborne_frames,
        "dest_contact_frames": dest_contact_frames,
        "simulated_seconds": round(float(d.time), 2),
        "wall_seconds": round(time.monotonic() - wall_t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics
