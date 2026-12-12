import numpy as np
import mujoco
from humanoid_skill_lab.perception.head_mount import calibrated_head_camera_id
from humanoid_skill_lab.types import Observation


class OnboardCamera:
    """Simulated onboard RGB-D camera with optical-frame output.

    Optical coordinates: right/down/forward. Installation is an experimental
    configuration, not a claim of calibrated physical G1 hardware placement.
    """
    def __init__(self, model, width=320, height=240, object_bodies=None, *, camera_name="onboard",
                 joint_names=None, scene_option=None, hybrid_renderer=None):
        self.model = model
        self.width, self.height = width, height
        self.cid = calibrated_head_camera_id(model, camera_name)
        self.camera_name = camera_name
        self.scene_option = scene_option
        self.encoder_addresses = np.arange(7, 36)
        self.encoder_joint_names = None
        if joint_names is not None:
            self.encoder_joint_names = tuple(joint_names)
            joints = [model.joint(name) for name in self.encoder_joint_names]
            if (len({joint.id for joint in joints}) != len(joints)
                    or any(joint.type[0] != mujoco.mjtJoint.mjJNT_HINGE for joint in joints)):
                raise ValueError("Encoder bindings must name distinct hinge joints")
            self.encoder_addresses = np.array([joint.qposadr[0] for joint in joints], dtype=int)
        self.hybrid_renderer = hybrid_renderer
        self.renderer = None if hybrid_renderer else mujoco.Renderer(model, height=height, width=width)
        f = height / (2*np.tan(np.deg2rad(model.cam_fovy[self.cid])/2))
        self.intrinsics = np.array([[f, 0, (width-1)/2], [0, f, (height-1)/2], [0, 0, 1.]])

    def joint_positions(self, data):
        """Sample the same encoder bindings between full camera observations."""
        return data.qpos[self.encoder_addresses].copy()

    def observe(self, data, mode):
        if mode != "onboard_vision":
            raise ValueError("Camera observations require onboard_vision")
        # mj_step may leave render transforms at the pre-integration pose.
        # Refresh before capturing RGB-D and encoders for the same instant.
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_camlight(self.model, data)
        if self.hybrid_renderer is not None:
            self.hybrid_renderer.update_kinematics(data)
            rgb, depth = self.hybrid_renderer.render()
        else:
            self.renderer.update_scene(data, camera=self.cid, scene_option=self.scene_option)
            rgb = self.renderer.render().copy()
            self.renderer.enable_depth_rendering()
            depth = self.renderer.render().copy()
            self.renderer.disable_depth_rendering()
        proprioception = {"joint_position": self.joint_positions(data).tolist()}
        return Observation(float(data.time), rgb, self.intrinsics.copy(), None,
                           proprioception, "camera", depth, encoder_joint_names=self.encoder_joint_names,
                           camera_name=self.camera_name)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
        self.hybrid_renderer = None
