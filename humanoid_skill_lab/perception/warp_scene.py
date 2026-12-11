"""Registered Atlas splats and MuJoCo Warp camera buffers."""
import numpy as np
from scipy.spatial.transform import Rotation

from scene_reconstruction.spz import decode_v2


def registered_splats(path, transform):
    """Convert SPZ v2 to metric positions, quaternion rotations and RGBA."""
    position, alpha, dc, log_scale, rotation, _ = decode_v2(path)
    matrix = np.asarray(transform["rotation"])
    scale = float(transform["scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Atlas registration requires a positive metric scale")
    basis = Rotation.from_matrix(matrix)
    position = basis.apply(position) * scale
    position += [*transform["translation_xy"], -transform["floor_y"] * scale]
    rotation = (basis * Rotation.from_quat(rotation)).as_quat()
    rgba = np.column_stack((np.clip(0.5 + 0.28209479177387814 * dc, 0, 1), alpha))
    return tuple(np.ascontiguousarray(values, dtype=np.float32) for values in
                 (position, rotation[:, [3, 0, 1, 2]], np.exp(log_scale) * scale, rgba))


class WarpSceneCamera:
    """Render registered Gaussian RGB and independent mesh-only metric depth."""

    def __init__(self, model, data, camera, splats, *, resolution=(320, 240),
                 rgb_groups=(0, 1, 2), depth_groups=(0, 1, 2),
                 contact_capacity=None, constraint_capacity=None,
                 use_shadows=True, samples_per_pixel=2):
        import mujoco_warp as mjw
        import warp as wp

        self.mjw = mjw
        self.model = mjw.put_model(model)
        self.data = mjw.put_data(model, data, nconmax=contact_capacity, njmax=constraint_capacity)
        self.camera = model.camera(camera).id
        active = [i == self.camera for i in range(model.ncam)]
        common = dict(cam_res=resolution, cam_active=active)
        position, rotation, scale, rgba = splats
        self.rgb_context = mjw.create_render_context(
            model, render_rgb=True, render_depth=False, enabled_geom_groups=list(rgb_groups),
            use_shadows=use_shadows, samples_per_pixel=samples_per_pixel,
            shadow_light_fraction=0.45,
            splat_position=position, splat_rotation=rotation, splat_scale=scale,
            splat_rgba=rgba, **common)
        self.depth_context = mjw.create_render_context(
            model, render_rgb=False, render_depth=True,
            enabled_geom_groups=list(depth_groups), **common)
        width, height = resolution
        self.rgb = wp.empty((1, height, width), dtype=wp.vec3)
        self.depth_shape = (height, width)

    def update_kinematics(self, data):
        """Mirror a CPU world's current render transforms without advancing it."""
        import warp as wp

        for name, dtype in (("geom_xpos", wp.vec3), ("geom_xmat", wp.mat33),
                            ("cam_xpos", wp.vec3), ("cam_xmat", wp.mat33)):
            destination = getattr(self.data, name)
            source = getattr(data, name)
            wp.copy(destination, wp.array(source.reshape(1, len(source), *dtype._shape_),
                                          dtype=dtype, device=destination.device))

    def render_rgb(self):
        self.mjw.refit_bvh(self.model, self.data, self.rgb_context)
        self.mjw.render(self.model, self.data, self.rgb_context)
        self.mjw.get_rgb(self.rgb_context, 0, self.rgb)
        return np.rint(np.clip(self.rgb.numpy()[0], 0, 1) * 255).astype(np.uint8)

    def render(self):
        rgb = self.render_rgb()
        self.mjw.refit_bvh(self.model, self.data, self.depth_context)
        self.mjw.render(self.model, self.data, self.depth_context)
        return rgb, self.depth_context.depth_data.numpy()[0].reshape(self.depth_shape)
