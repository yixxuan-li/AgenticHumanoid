"""Render full head-camera RGB-D videos from saved tabletop trajectories."""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from humanoid_skill_lab.integrations.tabletop import SCENE, SPLATS
from humanoid_skill_lab.perception.warp_scene import WarpSceneCamera, registered_splats


def replay(trial, output, splats, fps):
    model = mujoco.MjModel.from_xml_path(str(trial / "g1_dex3_scene.xml"))
    data = mujoco.MjData(model)
    with np.load(trial / "states.npz") as samples:
        states, times = samples["qpos"], samples["time"]
    data.qpos[:] = states[0]
    mujoco.mj_fwdPosition(model, data)
    camera = WarpSceneCamera(model, data, "head_rgbd", splats, resolution=(320, 240),
                             rgb_groups=(0, 1, 2), depth_groups=(0, 1, 2, 5),
                             contact_capacity=64, constraint_capacity=256)
    metrics = json.loads((trial / "metrics.json").read_text())
    label = metrics["task"]
    clock = np.arange(round(times[-1] * fps)) / fps
    indices = np.clip(np.searchsorted(times, clock, side="right"), 0, len(states)-1)
    indices[-1] = len(states)-1
    temporary = output.with_suffix(".tmp.mp4")
    try:
        with imageio.get_writer(temporary, fps=fps, codec="libx264", quality=8,
                                macro_block_size=1, pixelformat="yuv420p") as writer:
            for time, index in zip(clock, indices):
                data.qpos[:] = states[index]
                mujoco.mj_fwdPosition(model, data)
                camera.update_kinematics(data)
                rgb, depth = camera.render()
                valid = np.isfinite(depth) & (depth > 0)
                shade = np.zeros(depth.shape, dtype=np.uint8)
                shade[valid] = np.rint(255 * (1 - np.clip((depth[valid] - .2) / 2.8, 0, 1)))
                frame = Image.new("RGB", (640, 272), (20, 24, 31))
                frame.paste(Image.fromarray(rgb), (0, 32))
                frame.paste(Image.fromarray(shade), (320, 32))
                draw = ImageDraw.Draw(frame)
                draw.text((8, 2), label, fill="white")
                draw.text((8, 16), f"Head RGB  |  {time:05.2f} s", fill="white")
                draw.text((328, 16), "Head mesh depth  |  0.2-3.0 m, near is bright", fill="white")
                writer.append_data(np.asarray(frame))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()
    if not 1 <= args.fps <= 50:
        parser.error("Frame rate must be in 1–50 fps")
    args.output.mkdir(parents=True, exist_ok=True)
    registration = json.loads(SCENE.with_name("manifest.json").read_text())["worldlabs_native_to_sim"]
    splats = registered_splats(SPLATS, registration)
    for trial in args.trials:
        output = args.output / f"{trial.name}.mp4"
        if not output.exists():
            replay(trial, output, splats, args.fps)
        print(output, flush=True)


if __name__ == "__main__":
    main()
