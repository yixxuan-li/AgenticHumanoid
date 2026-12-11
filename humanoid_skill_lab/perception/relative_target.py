"""Convert a current RGB-D detection into a robot-relative reach target."""

import mujoco
import numpy as np

from humanoid_skill_lab.perception.head_mount import calibrated_head_camera_id
from humanoid_skill_lab.types import Observation, Pose


def camera_target_in_base(
    robot_model: mujoco.MjModel,
    camera_name: str,
    joint_names: list[str],
    observation: Observation,
    detection: Pose,
) -> np.ndarray:
    """Use calibrated robot kinematics and encoder readings, without live simulation state."""
    if (detection.source != "camera" or detection.frame != "camera_optical"
            or detection.timestamp != observation.timestamp):
        raise ValueError("Reach planning needs a detection from the current RGB-D frame")
    if not observation.has_calibrated_depth():
        raise ValueError("Reach planning needs calibrated, RGB-aligned depth")
    origin, rotation = camera_optical_in_base(robot_model, camera_name, joint_names, observation)
    return origin + rotation @ detection.position


def camera_optical_in_base(robot_model, camera_name, joint_names, observation):
    """Return the calibrated optical origin and rotation in the robot base."""
    _, origin, rotation = camera_kinematic_state(robot_model, camera_name, joint_names, observation)
    return origin, rotation


def camera_kinematic_state(robot_model, camera_name, joint_names, observation):
    """Compute the robot-relative camera transform and its source kinematic state."""
    if (observation.source != "camera" or observation.world_from_camera is not None
            or observation.oracle_poses or set(observation.proprioception) != {"joint_position"}):
        raise ValueError("Reach planning accepts only onboard RGB-D and joint encoders")
    if observation.encoder_joint_names is not None and observation.encoder_joint_names != tuple(joint_names):
        raise ValueError("Observation encoder order differs from the calibrated joint order")
    if observation.camera_name != camera_name:
        raise ValueError("Observation camera differs from the calibrated head camera")

    readings = np.asarray(observation.proprioception.get("joint_position"), dtype=float)
    if readings.shape != (len(joint_names),) or not np.isfinite(readings).all():
        raise ValueError("Reach planning needs finite encoder readings for all configured joints")

    root = robot_model.joint(0)
    if root.type[0] != mujoco.mjtJoint.mjJNT_FREE or root.qposadr[0] != 0:
        raise ValueError("Expected a floating-base robot kinematic model")
    root_body = root.bodyid[0]
    if (np.any(robot_model.body_rootid[1:] != root_body)
            or np.any(robot_model.body_rootid[robot_model.geom_bodyid] != root_body)):
        raise ValueError("Camera kinematics requires a robot-only calibration model")
    # Use an independent kinematic state with the robot base at the origin.
    state = mujoco.MjData(robot_model)
    state.qpos[:7] = (0., 0., 0., 1., 0., 0., 0.)
    for name, reading in zip(joint_names, readings, strict=True):
        joint = robot_model.joint(name)
        if joint.type[0] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Expected an encoder-driven hinge joint for {name}")
        state.qpos[joint.qposadr[0]] = reading
    mujoco.mj_kinematics(robot_model, state)
    mujoco.mj_camlight(robot_model, state)

    camera_id = calibrated_head_camera_id(robot_model, camera_name)
    mount_body = robot_model.cam_bodyid[camera_id]
    while mount_body and mount_body != root_body:
        mount_body = robot_model.body_parentid[mount_body]
    if not mount_body:
        raise ValueError("Reach planning requires a camera mounted on the robot")
    optical_to_camera = np.array([1., -1., -1.])
    return (state, state.cam_xpos[camera_id].copy(),
            state.cam_xmat[camera_id].reshape(3, 3) * optical_to_camera)
