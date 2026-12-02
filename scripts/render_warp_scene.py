"""Render one registered Atlas camera view and save raw mesh depth."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from humanoid_skill_lab.perception.warp_scene import WarpSceneCamera, registered_splats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--splats", required=True, type=Path)
    parser.add_argument("--camera", default="source_000")
    parser.add_argument("--model", type=Path, help="Composed robot and scene MJCF")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--probe-block", action="store_true", help="Render a falling free body")
    args = parser.parse_args()
    manifest = json.loads((args.scene / "manifest.json").read_text())
    splats = registered_splats(args.splats, manifest["worldlabs_native_to_sim"])
    spec = mujoco.MjSpec.from_file(str(args.model or args.scene / "scene.xml"))
    rgb_groups, depth_groups = (0, 2), (0, 1, 2)
    if args.model:
        for geom in spec.geoms:
            if geom.name.startswith("env_atlas_") and geom.group == 1:
                geom.group = 5
        rgb_groups, depth_groups = (0, 1, 2), (0, 1, 2, 5)
    model = spec.compile()
    if args.probe_block:
        initial = mujoco.MjData(model)
        mujoco.mj_forward(model, initial)
        view = initial.camera(args.camera)
        forward = -view.xmat.reshape(3, 3)[:, 2]
        body = spec.worldbody.add_body(name="warp_probe_block", pos=view.xpos + 0.65 * forward)
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.04, 0.04, 0.04),
                      mass=0.1, rgba=(1, 0.1, 0.05, 1))
        model = spec.compile()
    data = mujoco.MjData(model)
    if args.model:
        address = model.jnt_qposadr[model.body("pelvis").jntadr[0]]
        data.qpos[address:address + 3] = [*manifest["navigation"]["start"], 0.76]
        data.qpos[address + 3:address + 7] = [2**-0.5, 0, 0, 2**-0.5]
    mujoco.mj_forward(model, data)
    camera = WarpSceneCamera(model, data, args.camera, splats,
                             rgb_groups=rgb_groups, depth_groups=depth_groups)
    rgb, depth = camera.render()
    if not np.any(rgb) or not np.any(np.isfinite(depth) & (depth > 0)):
        raise RuntimeError("Warp did not return valid RGB and depth")
    args.output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(rgb).save(args.output / "rgb.png")
    np.save(args.output / "depth_m.npy", depth)
    if args.probe_block:
        address = model.body("warp_probe_block").jntadr[0]
        qpos = model.jnt_qposadr[address]
        start = camera.data.qpos.numpy()[0, qpos:qpos + 3]
        for _ in range(75):
            camera.mjw.step(camera.model, camera.data)
        camera.mjw.forward(camera.model, camera.data)
        end = camera.data.qpos.numpy()[0, qpos:qpos + 3]
        next_rgb, next_depth = camera.render()
        if not np.isfinite(end).all() or start[2] - end[2] < 0.03:
            raise RuntimeError("The Warp probe body did not fall")
        changed_rgb = int(np.count_nonzero(np.any(rgb != next_rgb, axis=-1)))
        changed_depth = int(np.count_nonzero(~np.isclose(depth, next_depth, equal_nan=True)))
        if not changed_rgb or not changed_depth:
            raise RuntimeError("Moving probe was not observed in both camera buffers")
        Image.fromarray(next_rgb).save(args.output / "probe_rgb.png")
        np.save(args.output / "probe_depth_m.npy", next_depth)
        (args.output / "probe.json").write_text(json.dumps({
            "start_m": start.tolist(), "end_m": end.tolist(),
            "changed_rgb_pixels": changed_rgb, "changed_depth_pixels": changed_depth,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
