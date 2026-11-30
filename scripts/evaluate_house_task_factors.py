"""Paired push rollouts that change one task factor at a time."""
import argparse
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_randomized_curriculum import execute_job
from humanoid_skill_lab.exploration.curriculum import adapt_program, generate_cases
from humanoid_skill_lab.integrations.screened_workcell import place_task
from humanoid_skill_lab.runner import write_json
from humanoid_skill_lab.skills.schema import load
from scene_reconstruction.provenance import scene_fingerprint


def variants(anchor):
    task = anchor["task_scene"]
    x, y, z = task["robot_position"]
    yaw = task["workcell_yaw"]
    from math import cos, sin

    def shift_root(distance, direction):
        return {"robot_position": [x + distance*cos(yaw+direction), y + distance*sin(yaw+direction), z]}

    ox, oy = task["object_xy"]
    tx, ty = task["target_xy"]
    return {
        "robot_start": {"forward": shift_root(.035, 0), "backward": shift_root(-.035, 0),
                        "left": shift_root(.035, 1.5707963267948966), "heading": {"yaw": task["yaw"] + .2}},
        "object_position": {"closer": {"object_xy": [ox-.025, oy]}, "farther": {"object_xy": [ox+.025, oy]},
                            "left": {"object_xy": [ox, oy+.035]}, "right": {"object_xy": [ox, oy-.035]}},
        "finish_configuration": {"short": {"target_xy": [tx-.025, ty]}, "long": {"target_xy": [tx+.035, ty]},
                                 "diagonal_left": {"target_xy": [tx, ty+.045]},
                                 "diagonal_right": {"target_xy": [tx, ty-.045]}},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--workcell", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--llm-tasks", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    screen = json.loads(args.workcell.read_text())
    identity = scene_fingerprint(args.scene)["sha256"]
    if identity != screen["scene_fingerprint"]:
        raise ValueError("Workcell screen belongs to different assets")
    if screen["status"] != "ready":
        write_json(args.output/"summary.json", {"status": "blocked_no_clear_workcell", "scene_sha256": identity,
                                               "executed": 0, "screen": screen})
        return
    anchor = generate_cases(43200,2,"test",independent_shapes=True,independent_distractors=True)[1]["config"]
    anchor["seconds"] = 35.
    place = screen["selected"][0]
    placement = (*place["position"][:2],place["yaw"])
    choices = variants(anchor)
    requested = {"robot_start":["backward","heading"],"object_position":["closer","right"],
                 "finish_configuration":["long","diagonal_left"]}
    llm_tasks = {}
    if args.llm_tasks and args.llm_tasks.exists():
        for spec in json.loads(args.llm_tasks.read_text())["tasks"]:
            family = spec["family"]
            if family in choices and spec["variant"] in choices[family]:
                llm_tasks[(family,spec["variant"])] = spec
                if spec["variant"] not in requested[family]:
                    requested[family].append(spec["variant"])
    cases = [("nominal","nominal",anchor)]
    for family,names in requested.items():
        for name in names:
            cfg = deepcopy(anchor)
            cfg["task_scene"].update(choices[family][name])
            cases.append((family,name,cfg))
    source = load(ROOT/"skill_library/push_active_perception_20261126/skill.json")
    programs = {name:adapt_program(source,name,1) for name in ("as_saved","hybrid_approach")}
    jobs = []
    for family,name,cfg in cases:
        config=place_task(cfg,args.scene,placement)
        case={"id":f"{family}_{name}","horizon":1,"axis":family,"config":config}
        if (family,name) in llm_tasks:
            case["llm_task"]=llm_tasks[(family,name)]
        for representation,program in programs.items():
            jobs.append({"id":f"{case['id']}_{representation}","case":case,
                         "representation":representation,"program":program})
    suite = {"scene_sha256":identity,"anchor":"previously successful seed 43201 diagnostic layout","jobs":jobs}
    path=args.output/"suite.json"
    if path.exists() and json.loads(path.read_text())!=suite:
        raise ValueError("Resume would change the suite")
    write_json(path,suite)
    run=partial(execute_job,output=args.output,device=args.device,video=False)
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
            results=list(pool.map(run,jobs))
    else:
        results=list(map(run,jobs))
    write_json(args.output/"summary.json",{"status":"completed","scene_sha256":identity,"results":results})


if __name__=="__main__":
    main()
