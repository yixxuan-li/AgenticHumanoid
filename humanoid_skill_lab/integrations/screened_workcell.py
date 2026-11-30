"""Select and place an authored task in a screened reconstructed room."""
from copy import deepcopy
import json
import math

from humanoid_skill_lab.provenance import ROOT


SCENES = ("freiburg1_room", "freiburg2_desk", "freiburg3_long_office_household")
DEFAULT_STUDY = ROOT / "outputs/robustness_20261125"


def screened_workcell(study_root, name):
    capture = study_root / name
    scene = capture / "metric_scene"
    try:
        screen = json.loads((capture / "metric_workcell_screen.json").read_text())
    except FileNotFoundError as error:
        raise ValueError(f"Missing reconstructed workcell screening for {name} in {study_root}") from error
    if screen["status"] != "ready" or not screen["selected"]:
        raise ValueError(f"No screened workcell is available in {name}")
    from scene_reconstruction.provenance import scene_fingerprint

    if scene_fingerprint(scene)["sha256"] != screen["scene_fingerprint"]:
        raise ValueError(f"Scene {name} changed after workcell screening")
    place = screen["selected"][0]
    return scene, (*place["position"][:2], place["yaw"])


def place_task(config, scene, placement):
    config = deepcopy(config)
    task = config["task_scene"]
    x, y, yaw = placement
    dx, dy = (task["robot_position"][i] - task["workcell_position"][i] for i in range(2))
    turn = yaw - task["workcell_yaw"]
    cosine, sine = math.cos(turn), math.sin(turn)
    task.update(workcell_position=[x, y, 0.], workcell_yaw=yaw, yaw=task["yaw"] + turn,
                robot_position=[x + cosine*dx - sine*dy, y + sine*dx + cosine*dy,
                                task["robot_position"][2]])
    config["scene_directory"] = str(scene.resolve())
    return config


def reconstructed_experiment(study_root):
    """Default exploration splits use distinct reconstructed captures."""
    from humanoid_skill_lab.exploration.curriculum import generate_cases

    config = json.loads((ROOT / "humanoid_skill_lab/configs/experiment.json").read_text())
    for split, name, seed in [
        ("development", "freiburg2_desk", 41200),
        ("validation", "freiburg3_long_office_household", 42200),
        ("test", "freiburg1_room", 47200),
    ]:
        scene, placement = screened_workcell(study_root, name)
        count = len(config[split])
        layouts = generate_cases(seed, count * 4, split, independent_shapes=True, independent_distractors=True)
        config[split] = [place_task(case["config"], scene, placement)
                         for case in layouts if case["horizon"] == 1][:count]
    config.update(observation_mode="onboard_vision", episode_seconds=35)
    return config
