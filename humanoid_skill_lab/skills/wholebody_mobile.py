"""Whole-body mobile manipulation skills: ground pick, bimanual carry, and bimanual handoff (>=5 m)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from humanoid_skill_lab.provenance import ROOT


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
    start_xy: tuple[float, float] | None = None
    end_xy: tuple[float, float] | None = None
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


def default_spec(task_kind: str, scene_name: str = "coastal") -> MobileTaskSpec:
    scene_map = {
        "coastal": ROOT / "outputs/dex3_comparison_v2/scenes/coastal",
        "urban": ROOT / "outputs/dex3_comparison_v2/scenes/urban",
        "office": ROOT / "outputs/worldlabs_scene",
    }
    scene_dir = scene_map[scene_name]

    if task_kind == "ground_pick_5m":
        return MobileTaskSpec(
            task_kind=task_kind,
            scene_dir=scene_dir,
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
    """Reject use of the retired map-driven mobile executor."""
    if task.start_xy is None or task.end_xy is None:
        raise RuntimeError("no_feasible_corridor: no corridor was supplied or derived from onboard observations")
    raise RuntimeError("onboard_navigation_unavailable: the legacy mobile runner requires privileged scene state")
