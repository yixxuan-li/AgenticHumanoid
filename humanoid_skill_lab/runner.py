"""Build evaluator fixtures and reject the retired simulator-state runner."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .provenance import ROOT


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def add_fixture_camera(spec):
    """Apply the same fixed mount to the sensor fixture and calibration."""
    angle = math.radians(50)
    rotation = np.array([[0, math.sin(angle), -math.cos(angle)], [-1, 0, 0], [0, math.cos(angle), math.sin(angle)]])
    spec.body("torso_link").add_camera(name="onboard", pos=[.10, 0, .24], fovy=75,
                                       quat=Rotation.from_matrix(rotation).as_quat(scalar_first=True))


def make_scene(output, config):
    import mujoco
    from scene_reconstruction.scalebfm import build_robot_scene
    from .integrations.scalebridge.backend import SOURCE
    robot = SOURCE / "ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof.xml"
    path = output / "scene.xml"
    imported = config.get("scene_directory")
    if imported:
        from .integrations.reconstructed_scene import load_scene
        source_scene = Path(load_scene(imported)["xml"])
    else:
        source_scene = ROOT / "humanoid_skill_lab/scenes/tabletop.xml"
    if config.get("task_scene"):
        from .integrations.task_scene import compose
        source_scene = compose(source_scene if imported else None, config["task_scene"], output/"task_environment.xml")
    build_robot_scene(robot, source_scene, path)
    spec = mujoco.MjSpec.from_file(str(path))
    if not imported and not config.get("task_scene"):
        spec.body("env_cube").pos[:2] = config.get("object_xy", [.45, -.18])
        spec.body("env_target").pos[:2] = config.get("target_xy", [.60, -.18])
    add_fixture_camera(spec)
    spec.compile()
    path.write_text(spec.to_xml())
    return path


def run_episode(program, config, output, device="cuda", video=True, baseline=None, probe=None):
    """Validate legacy arguments and stop before starting an episode."""
    if probe == "navigate":
        navigation_goals = np.asarray(config.get("navigation_waypoints_xy"), dtype=float)
        if (navigation_goals.ndim != 2 or navigation_goals.shape[1] != 2
                or not len(navigation_goals) or not np.isfinite(navigation_goals).all()):
            raise ValueError("Independent navigation waypoints must contain finite XY coordinates")
    task_scene = config.get("task_scene")
    if task_scene:
        from .integrations.task_scene import validate_task
        validate_task(task_scene)
    if config.get("scene_directory"):
        from .integrations.reconstructed_scene import load_scene
        load_scene(config["scene_directory"])
        if probe is None and not task_scene:
            raise ValueError("Imported scenes support controller probes and the existing navigation workflow. Push exploration needs declared task bindings and an independent scene evaluator; static reconstructed furniture is not a validated manipulation target.")
    raise RuntimeError("onboard_localization_unavailable: the legacy runner consumed simulator world-frame poses")
