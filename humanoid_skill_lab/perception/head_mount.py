"""Fixed optical mount for the Dex3 asset's rigid head."""
import math

import mujoco
from scipy.spatial.transform import Rotation

from humanoid_skill_lab.types import HEAD_CAMERA_MOUNTS


def calibrated_head_camera_id(model, camera_name):
    """Resolve one of the two calibrated G1 head-camera mounts."""
    if camera_name not in HEAD_CAMERA_MOUNTS:
        raise ValueError("Onboard RGB-D requires a calibrated G1 head camera")
    camera_id = model.camera(camera_name).id
    body_id = int(model.cam_bodyid[camera_id])
    root_body_id = int(model.body_rootid[body_id])
    parent_name = model.body(int(model.body_parentid[body_id])).name
    if (model.body(body_id).name != HEAD_CAMERA_MOUNTS[camera_name]
            or model.body(root_body_id).name != "pelvis"
            or (camera_name == "head_rgbd" and parent_name != "torso_link")
            or model.cam_mode[camera_id] != mujoco.mjtCamLight.mjCAMLIGHT_FIXED):
        raise ValueError("Onboard RGB-D requires a calibrated rigid head-camera mount")
    return camera_id


def add_dex3_head_camera(spec):
    """Mount the camera ahead of the head shell without adding a joint."""
    head = spec.body("head_link")
    if head is None:
        # In the supplied MJCF the head shell is rigidly attached to the trunk.
        head = spec.body("torso_link").add_body(name="head_link", pos=(0.004, 0, 0.406))
    pitch = math.radians(50)
    axes = [[0, math.sin(pitch), -math.cos(pitch)],
            [-1, 0, 0],
            [0, math.cos(pitch), math.sin(pitch)]]
    return head.add_camera(name="head_rgbd", pos=(0.115, 0, 0.025), fovy=75,
                           quat=Rotation.from_matrix(axes).as_quat(scalar_first=True))
