"""Paired fixed-yaw and camera-adaptive landmark-facing probes."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import math

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_scene_positions import preflight
from humanoid_skill_lab.exploration.curriculum import generate_cases
from humanoid_skill_lab.provenance import canonical_hash
from humanoid_skill_lab.runner import run_episode, write_json
from humanoid_skill_lab.instructions import orientation_programs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--placement", nargs=3, type=float, metavar=("X", "Y", "YAW"))
    args = parser.parse_args()
    if bool(args.scene) != bool(args.placement):
        parser.error("--scene and --placement must be supplied together")
    args.output.mkdir(parents=True, exist_ok=True)
    cases = generate_cases(46200, 6, "test")
    rows = []
    for case, marker_y in zip(cases, [-.22, -.12, .0, .12, .22, -.05], strict=True):
        config = deepcopy(case["config"])
        config["seconds"] = 12.
        task = config["task_scene"]
        task.update(waypoints=[], distractors=[], target_xy=[.59, marker_y])
        if args.scene:
            x, y, yaw = args.placement
            dx, dy = (task["robot_position"][i] - task["workcell_position"][i] for i in range(2))
            delta = yaw - task["workcell_yaw"]
            task.update(workcell_position=[x, y, 0.], workcell_yaw=yaw, yaw=task["yaw"] + delta,
                        robot_position=[x + math.cos(delta)*dx - math.sin(delta)*dy,
                                        y + math.sin(delta)*dx + math.cos(delta)*dy, task["robot_position"][2]])
            config["scene_directory"] = str(args.scene.resolve())
        for name, program in orientation_programs().items():
            job = f'{case["id"]}_{name}'
            path = args.output / f"{job}_result.json"
            identity = canonical_hash({"config": config, "program": program, "probe": "orient"})
            if path.exists():
                row = json.loads(path.read_text())
                if row["identity"] != identity:
                    raise ValueError("Resume identity mismatch")
            else:
                row = {"id": job, "case": case["id"], "representation": name, "identity": identity,
                       "config": config, "success": False, "physics_executed": False}
                audit = preflight(config, args.output / (job + "_preflight"))
                row["preflight"] = audit
                row["status"] = audit["status"]
                if audit["status"] == "ready":
                    metrics = run_episode(program, config, args.output / job, args.device, False, probe="orient")
                    row.update(status="executed", success=metrics["success"], physics_executed=True, metrics=metrics)
                write_json(path, row)
                print(job, row["status"], row["success"], flush=True)
            rows.append(row)
    groups = {name: {"cases": len(cases), "successes": sum(row["success"] for row in rows if row["representation"] == name),
                     "executed": sum(row["physics_executed"] for row in rows if row["representation"] == name)} for name in orientation_programs()}
    write_json(args.output / "summary.json", {"status": "completed", "groups": groups, "rows": rows,
                                              "programs": orientation_programs(), "used_for_tuning": False})


if __name__ == "__main__":
    main()
