"""Validate held navigation and rerun all Dex3 reference acceptance cases."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.exploration.demonstration import load_demonstration_manifest
from humanoid_skill_lab.provenance import digest
from humanoid_skill_lab.skills.dex3_transfer import action_version, check_program
from humanoid_skill_lab.symbolic.dex3_execution import transfer_operators
from humanoid_skill_lab.symbolic.knowledge import Knowledge


FAMILIES = ("transfer", "sort", "ordered_stow", "cross_workcell")
VALIDATION_CONFIGURATIONS = (((0., 0.), (0., 0.)), ((.004, .002), (.002, -.004)),
                             ((-.004, .002), (-.003, .003)))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class Recheck:
    def __init__(self, args):
        self.args = args
        self.output = ROOT / "outputs/controller/pick" / args.name
        self.output.mkdir(parents=True, exist_ok=args.resume)
        self.env = {key: value for key, value in os.environ.items()
                    if not any(secret in key.upper() for secret in ("API_KEY", "API_TOKEN", "AUTH_TOKEN"))}
        self.program = check_program(read(args.acquisition / "candidate_program.json"))
        self.knowledge = read(args.acquisition / "knowledge.json")
        if {operator.skill for operator in transfer_operators(self.knowledge, self.program)} != {"pick", "place"}:
            raise ValueError("Pick and place must pass independent validation first")
        self.program = check_program({**self.program, "carry": {
            "speed_m_s": args.carry_speed, "settle_seconds": args.carry_settle,
        }})
        self.program_path = self.output / "program.json"
        if args.resume and check_program(read(self.program_path)) != self.program:
            raise ValueError("Resume requires the same reference program")
        write(self.program_path, self.program)
        self.knowledge_path = self.output / "knowledge.json"
        self.index = read(self.output / "trial_index.json") if args.resume else {}

    def trial(self, name, family, *, source=(0., 0.), destination=(0., 0.), contrast=(), task=None):
        directory = self.output / name
        directory.mkdir(exist_ok=False)
        command = [sys.executable, "-u", str(ROOT / "scripts/run_pick.py"), "--transfer", "--warp-physics",
                   "--scene", str(self.args.scene), "--splats", str(self.args.splats),
                   "--workcell", str(self.args.workcell), "--transfer-program", str(self.program_path),
                   "--run-name", f"{self.args.name}/{name}", "--family", family,
                   "--source-offset", *map(str, source), "--destination-offset", *map(str, destination), *contrast]
        if task is not None:
            command.extend(("--structured-task", str(task), "--knowledge", str(self.knowledge_path)))
        with (directory / "run.log").open("w") as log:
            process = subprocess.run(command, cwd=ROOT, env=self.env, stdout=log, stderr=subprocess.STDOUT)
        record = read(directory / "metrics.json") if process.returncode == 0 else None
        self.index[name] = {
            "family": family, "returncode": process.returncode,
            "success": bool(record and record["success"]),
            "stage": record["assessment"]["first_failed_gate"] if record else "launch",
            "metrics": str(directory / "metrics.json") if record else None,
            "metrics_sha256": digest(directory / "metrics.json") if record else None,
            "telemetry_sha256": {path.name: digest(path) for path in directory.glob("transfer_telemetry*.npz")},
        }
        write(self.output / "trial_index.json", self.index)
        print(json.dumps({name: self.index[name]}), flush=True)
        return record

    def validate_carry(self):
        knowledge = Knowledge(self.knowledge["rules"])
        index = len(knowledge.rules)
        knowledge.propose({
            "skill": "carry", "skill_version": self.program["version"],
            "preconditions": ["holding(right,cube)"],
            "add_effects": ["robot_at(destination)", "visible(pad)"],
            "delete_effects": ["robot_at(source)"],
            "status": "candidate", "evidence": {},
        })

        def effects(report):
            if report is None:
                return False
            assessment = report["assessment"]
            arrival = assessment["gate_times_s"].get("held_navigation")
            return (assessment["safe"] and arrival is not None and any(
                observation["destination"] is not None
                for observation in report["visual_observations"] if arrival <= observation["time_s"] <= arrival + 2.8))

        for number, (source, goal) in enumerate(VALIDATION_CONFIGURATIONS):
            label = f"carry_validation_{number}"
            result = self.trial(label, "cross_workcell", source=source, destination=goal)
            knowledge.record(index, label, "validation", effects(result))
        absent = self.trial("carry_without_holding", "cross_workcell", contrast=("--empty-grasp",))
        contrast = [{
            "condition": "holding(right,cube)", "split": "validation",
            "only_changed_condition": bool(absent and "lift" not in absent["assessment"]["gate_times_s"]),
            "present_success": "carry_validation_0" in knowledge.rules[index]["evidence"].get("validation_success", []),
            "absent_success": effects(absent),
            "present": "carry_validation_0", "absent": "carry_without_holding",
        }]
        rule = knowledge.rules[index]
        try:
            knowledge.validate(index, contrast, 1.)
        except ValueError as error:
            rule["evidence"]["validation_blocker"] = str(error)
            rule["evidence"]["contrastive_trials"] = contrast
        rule["evidence"]["action_sha256"] = action_version(self.program, "carry")["sha256"]
        write(self.knowledge_path, knowledge.snapshot())
        return rule["status"] == "validated"

    def execute(self):
        if self.args.resume:
            recorded = read(self.knowledge_path)
            if "carry" not in {operator.skill for operator in transfer_operators(
                    recorded, self.program, cross_workcell=True)}:
                raise ValueError("Resume requires accepted held-navigation evidence")
        elif not self.validate_carry():
            write(self.output / "status.json", {"status": "carry_validation_failed"})
            return
        for family in FAMILIES:
            identity = f"reference_{family}"
            if self.index.get(identity, {}).get("success"):
                continue
            task_dir = self.output / f"task_{family}"
            run_identity = identity
            if self.args.resume and task_dir.exists():
                attempt = 1
                while (self.output / f"task_{family}_attempt_{attempt}").exists():
                    attempt += 1
                task_dir.rename(self.output / f"task_{family}_attempt_{attempt}")
                if identity in self.index:
                    self.index[f"prior_{identity}_{attempt}"] = self.index[identity]
                run_identity = f"{identity}_retry_{attempt}"
            command = [sys.executable, str(ROOT / "scripts/generate_dex3_task.py"), "--scene", str(self.args.scene),
                       "--program", str(self.program_path), "--knowledge", str(self.knowledge_path),
                       "--family", family, "--output", str(task_dir)]
            if self.args.model is not None:
                command.extend(("--model", str(self.args.model)))
            else:
                command.extend(("--llm-config", str(self.args.llm_config)))
                if self.args.bashrc:
                    command.append("--bashrc")
            acquired_frames = sorted(self.args.acquisition.glob("*/head_0000.png"))
            if acquired_frames:
                command.extend(("--image", str(acquired_frames[0])))
            with (self.output / f"generate_{family}.log").open("w") as log:
                result = subprocess.run(command, cwd=ROOT, env=self.env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode != 0:
                self.index[f"reference_{family}"] = {"success": False, "stage": "task_generation",
                                                     "returncode": result.returncode}
                write(self.output / "trial_index.json", self.index)
                continue
            self.trial(run_identity, family, task=task_dir / "task.json")
            self.index[identity] = self.index[run_identity]
            write(self.output / "trial_index.json", self.index)
        passed = all(self.index[f"reference_{family}"]["success"] for family in FAMILIES)
        write(self.output / "status.json", {"status": "accepted" if passed else "reference_failed"})
        if passed:
            write(self.output / "acceptance.json", {
                "demonstrations": [str(path.resolve()) for path in self.args.demonstration],
                "runs": {family: self.index[f"reference_{family}"]["metrics"] for family in FAMILIES},
                "knowledge_sha256": digest(self.knowledge_path), "program_sha256": digest(self.program_path),
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    for name in ("scene", "splats", "workcell", "acquisition"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--llm-config", type=Path, default=ROOT / "humanoid_skill_lab/configs/llm.json")
    parser.add_argument("--bashrc", action="store_true")
    parser.add_argument("--model", type=Path, help="Optional local Qwen3-VL snapshot for planning ablation")
    parser.add_argument("--demonstration", action="append", type=Path, required=True)
    parser.add_argument("--carry-speed", type=float, default=.14)
    parser.add_argument("--carry-settle", type=float, default=.4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    demos = [load_demonstration_manifest(path) for path in args.demonstration]
    if Path(args.name).name != args.name or not {"retrieved_video", "generated_keyframes"} <= {
        demo["kind"] for demo in demos
    }:
        parser.error("Provide a run name and both online demonstration manifests")
    Recheck(args).execute()


if __name__ == "__main__":
    main()
