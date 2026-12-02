"""A local instruction prompt for the simulated G1 task library."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from .integrations.screened_workcell import place_task, screened_workcell
from .provenance import ROOT

TASKS = {
    "push": ("push", "push the object", "push the object into the green goal"),
    "push 2 goals": ("push 2 goals", "push through two goals"),
    "push 3 goals": ("push 3 goals", "push through three goals"),
    "face left": ("face left", "face the left landmark"),
    "face center": ("face center", "face the center landmark", "face the landmark"),
    "face right": ("face right", "face the right landmark"),
    "stand": ("stand", "stand still"),
    "reach": ("reach", "reach forward"),
    "change height": ("change height", "lower and raise"),
    "turn": ("turn", "turn in place"),
}


def resolve(instruction):
    normalized = " ".join(re.findall(r"[a-z0-9]+", instruction.lower()))
    return next((task for task, aliases in TASKS.items() if normalized in aliases), None)


def orientation_programs():
    from .skills.schema import check

    common = [
        {"id": "settle", "primitive": "wait", "parameters": {"duration": 2.}, "next": "sense"},
        {"id": "sense", "primitive": "observe", "parameters": {"duration": .1},
         "success_when": "visible(target)", "timeout": .8, "next": "orient", "on_timeout": "abort"},
        {"id": "hold", "primitive": "wait", "parameters": {"duration": 2.}},
        {"id": "abort", "primitive": "wait", "parameters": {"duration": .1}},
    ]
    moves = {
        "fixed": {"primitive": "move_root_world", "parameters": {
            "position": [0., 0., .76], "duration": 3.,
            "quaternion_wxyz": [.9887710779360422, 0., 0., -.14943813247359922]}},
        "adaptive": {"primitive": "orient_to_pose", "parameters": {
            "reference": "target", "max_yaw": .55, "duration": 3.}},
    }
    return {
        name: check({"name": f"orient_{name}", "version": 1, "frame": "episode", "max_transitions": 5,
                     "stages": [*common[:2], {"id": "orient", "next": "hold", **motion}, *common[2:]]})
        for name, motion in moves.items()
    }


def prepare(task):
    from .exploration.curriculum import adapt_program, generate_cases
    from .skills.schema import load

    if task.startswith("push"):
        horizon = {"push": 1, "push 2 goals": 2, "push 3 goals": 3}[task]
        seed, index, seconds = {1: (43200, 9, 35.), 2: (44200, 6, 55.), 3: (45200, 7, 75.)}[horizon]
        case = generate_cases(seed, index + 1, "test", independent_shapes=True, independent_distractors=True)[index]
        source = load(ROOT / "skill_library/push_active_perception_20261126/skill.json")
        representation = "hybrid_approach" if horizon == 1 else "ordered_adaptive"
        return adapt_program(source, representation, horizon), {**case["config"], "seconds": seconds}, None
    if task.startswith("face"):
        marker_y = {"face left": .22, "face center": 0., "face right": -.22}[task]
        case = generate_cases(46200, 5, "test")[4]
        config = deepcopy(case["config"])
        config["seconds"] = 12.
        config["task_scene"].update(waypoints=[], distractors=[], target_xy=[.59, marker_y])
        return orientation_programs()["adaptive"], config, "orient"

    filename, probe, seconds = {
        "stand": ("stand", "stand", 8.), "reach": ("reach", "reach", 10.),
        "change height": ("body_height", "height", 14.), "turn": ("turn", "turn", 12.),
    }[task]
    program = load(ROOT / "humanoid_skill_lab" / "configs" / f"{filename}.json")
    program["frame"] = "episode"
    config = generate_cases(46200, 1, "demo")[0]["config"]
    config["seconds"] = seconds
    config["task_scene"].update(waypoints=[], distractors=[])
    return program, config, probe


def run_prompt(args):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("EGL_PLATFORM", "surfaceless")

    def resolve_via_planner(instruction, plan_dir):
        from .integrations import tabletop
        from .symbolic.openai_planner import plan_instruction

        if getattr(args, "no_llm_planner", False):
            pick = tabletop.resolve_pick(instruction)
            if pick:
                return {"supported": True, "mode": "tabletop_pick", "object": pick[0], "surface": pick[1],
                        "planner_backend": "deterministic_regex"}
            task = resolve(instruction)
            if task is not None:
                return {"supported": True, "mode": "skill_task", "task": task,
                        "planner_backend": "deterministic_regex"}
            return {"supported": False, "reason": "Unknown instruction. Type 'help' for the task list.",
                    "planner_backend": "deterministic_regex"}

        return plan_instruction(
            instruction,
            catalog=tabletop.ASSETS,
            surfaces=tabletop.SURFACES,
            skill_tasks=TASKS,
            output=plan_dir,
            llm_config=getattr(args, "llm_config", None),
            bashrc=getattr(args, "bashrc", False),
            inherit_credentials=not getattr(args, "bashrc", False),
            local_model=getattr(args, "vision_snapshot", None),
        )

    def execute(instruction):
        from .integrations import tabletop

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        try:
            if args.preview:
                with TemporaryDirectory(prefix="instruct-plan-") as plan_dir:
                    planned = resolve_via_planner(instruction, Path(plan_dir) / "plan")
            else:
                planned = resolve_via_planner(instruction, args.output / f"{stamp}_plan")
        except Exception as error:
            print(error)
            return False

        if not planned.get("supported"):
            print(planned.get("reason", "Unsupported instruction."))
            return False

        if planned["mode"] in {"tabletop_pick", "tabletop_place", "tabletop_sort"}:
            if planned["mode"] == "tabletop_sort":
                names = planned["objects"]
                name = names[0]
                tabletop_task = "ordered_sort"
                extra_args = ["--tabletop-task", "ordered_sort", "--tabletop-objects", *names]
            elif planned["mode"] == "tabletop_place":
                name = planned["object"]
                tabletop_task = "pick_place"
                extra_args = ["--tabletop-task", "pick_place"]
            else:
                name = planned["object"]
                tabletop_task = "pick"
                extra_args = ["--tabletop-task", "pick"]
            base = [sys.executable, str(ROOT / "scripts/run_pick.py"), "--tabletop", name,
                    *extra_args, "--seed", str(args.seed), "--scene", str(tabletop.SCENE)]
            if args.preview:
                with TemporaryDirectory(prefix="tabletop-preview-") as directory:
                    result = subprocess.run([*base, "--tabletop-preview", "--output", directory],
                                            cwd=ROOT, check=False, capture_output=True, text=True)
                    if result.returncode != 0:
                        if result.stderr:
                            print(result.stderr.strip())
                        return False
                    preview_payload = json.loads(result.stdout)
                    preview_payload["tabletop_task"] = tabletop_task
                    preview_payload["plan"] = planned
                    preview_payload["perception_backend"] = (
                        "local_qwen3_vl" if args.vision_snapshot is not None else "openai_api"
                    )
                    print(json.dumps(preview_payload, indent=2))
                    return True
            output = args.output / f"{stamp}_{tabletop_task}_{name}"
            command = [*base, "--output", str(output.resolve()), "--device", args.device]
            if args.vision_snapshot is not None:
                command.extend(["--vision-snapshot", str(args.vision_snapshot.resolve())])
            else:
                command.extend(["--llm-config", str(args.llm_config.resolve())])
                if getattr(args, "bashrc", False):
                    command.append("--bashrc")
            if not args.no_video:
                command.append("--video")
            result = subprocess.run(command, cwd=ROOT, check=False)
            metrics_path = output / "metrics.json"
            if result.returncode == 0 and metrics_path.is_file():
                metrics = json.loads(metrics_path.read_text())
                if metrics["success"]:
                    print("Passed.")
                else:
                    print(f"Failed at {metrics['first_failed_gate']}.")
                print(f"Metrics  {metrics_path}")
            return result.returncode == 0

        task = planned["task"]
        program, config, probe = prepare(task)
        scene, placement = screened_workcell(args.scene_study, args.scene)
        config = place_task(config, scene, placement)
        if args.preview:
            print(json.dumps({"task": task, "program": program["name"], "probe": probe,
                              "scene": args.scene, "plan": planned, "config": config}, indent=2))
            return True
        from .runner import run_episode
        output = args.output / f"{stamp}_{task.replace(' ', '_')}"
        print(f"Running {task} in {args.scene}. Results will be saved to {output}", flush=True)
        metrics = run_episode(program, config, output, args.device, not args.no_video, probe=probe)
        print(f"{'Passed' if metrics['success'] else 'Did not meet the success criteria'}.")
        print(f"Metrics  {output / 'metrics.json'}")
        if not args.no_video:
            print(f"Video    {output / 'onboard.mp4'}")
            print(f"Overview {output / 'overview.mp4'}")
        return True

    if args.instruction:
        if not execute(" ".join(args.instruction)):
            raise SystemExit(2)
        return

    print(f"G1 simulator in {args.scene}. Type a task, 'help' for tasks, or 'quit' to leave.")
    while True:
        try:
            instruction = input("G1 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if instruction.lower() in {"quit", "exit"}:
            return
        if instruction.lower() == "help":
            print(", ".join(TASKS) + ", pick <object> from the desk")
        elif instruction:
            try:
                execute(instruction)
            except Exception as error:
                print(f"Run failed ({type(error).__name__}): {error}")
