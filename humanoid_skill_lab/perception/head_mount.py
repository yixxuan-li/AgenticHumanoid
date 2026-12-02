"""Fixed optical mount for the Dex3 asset's rigid head."""
import math

from scipy.spatial.transform import Rotation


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
