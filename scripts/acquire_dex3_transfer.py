"""Acquire bounded Dex3 programs using actual trials and advisory demonstrations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.exploration.demonstration import load_demonstration_manifest
from humanoid_skill_lab.exploration.gpt_client import GPTClient
from humanoid_skill_lab.provenance import digest
from humanoid_skill_lab.skills.dex3_transfer import PICK_FIELDS, PLACE_FIELDS, action_version, check_program
from humanoid_skill_lab.symbolic.knowledge import Knowledge


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class Acquisition:
    def __init__(self, args):
        self.args = args
        self.output = ROOT / "outputs/controller/pick" / args.name
        self.output.mkdir(parents=True, exist_ok=False)
        self.client = GPTClient(json.loads(args.llm_config.read_text())) if args.llm_config else None
        self.demonstrations = [load_demonstration_manifest(path) for path in args.demonstration]
        self.history = []
        self.program = {"version": 0, "pick": None, "place": None}
        self.index = 0

    def run(self, program, label, *, source=(0, 0), destination=(0, 0), contrast=()):
        trial = self.output / f"{self.index:02d}_{label}"
        trial.mkdir()
        self.index += 1
        save(trial / "program.json", program)
        command = [sys.executable, "-u", str(ROOT / "scripts/run_pick.py"), "--transfer",
                   "--scene", str(self.args.scene.resolve()), "--splats", str(self.args.splats.resolve()),
                   "--transfer-program", str(trial / "program.json"), "--run-name",
                   f"{self.args.name}/{trial.name}", "--source-offset", *map(str, source),
                   "--destination-offset", *map(str, destination), *contrast]
        if self.args.warp_physics:
            command.append("--warp-physics")
        env = {key: value for key, value in os.environ.items()
               if not any(secret in key.upper() for secret in ("API_KEY", "API_TOKEN", "AUTH_TOKEN"))}
        with (trial / "run.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        metrics = json.loads((trial / "metrics.json").read_text())
        result = {
            "trial": trial.name, "program": program, "assessment": metrics["assessment"],
            "scene": metrics["scene_fingerprint"], "physics": metrics["physics"],
            "source_offset_m": source, "destination_offset_m": destination,
            "first_observation": metrics["visual_observations"][0],
            "localization_observations": sum(x["block"] is not None for x in metrics["visual_observations"]),
            "contact_parts": metrics["contact_parts"], "wrist_error_m": metrics["mean_wrist_tracking_error_m"],
            "program_file_sha256": digest(trial / "program.json"),
            "evidence_sha256": digest(trial / "transfer_telemetry.npz"),
        }
        save(trial / "evidence_index.json", result)
        print(json.dumps(result), flush=True)
        return result, sorted(trial.glob("head_*.png"))

    def learn(self, skill, frames):
        fields = PICK_FIELDS if skill == "pick" else PLACE_FIELDS
        selected = "pick_success" if skill == "pick" else "success"
        if skill == "pick":
            alternatives = [dict(forward_offset_m=forward, height_offset_m=height,
                                 lateral_offset_m=0., lift_m=.18)
                            for forward in (.10, .12, .14, .16)
                            for height in (.04, .06, .07)]
        else:
            alternatives = [dict(release_clearance_m=clearance, lateral_adjustment_m=lateral, carry_seconds=seconds)
                            for clearance in (.027, .036, .047)
                            for lateral in (0., -.012, .012)
                            for seconds in (3., 3.5)]
        for attempt in range(min(self.args.rounds, len(alternatives))):
            context = {
                "task": "Use the head RGB-D to grasp a red 5 cm cube and set it on the cyan pad.",
                "acquire": skill, "current_skill": self.program, "parameter_bounds": fields,
                "controller": ("An upright Unitree G1 uses its Dex3 right hand and ScaleBFM wrist references. "
                               "The wrist is behind the object along the forward axis. For pick the vertical offset "
                               "is above the cube center. For place release_clearance_m is added to the pad top "
                               "and to the pick height offset in the wrist reference."),
                "trial_feedback": [{key: report[key] for key in
                                    ("program", "assessment", "contact_parts", "wrist_error_m")}
                                   for report in self.history[-4:]],
                "advisory_demonstrations": [{k: v for k, v in item.items() if k != "image_paths"}
                                            for item in self.demonstrations],
            }
            hints = [item["image_paths"][len(item["image_paths"]) // 2] for item in self.demonstrations]
            observed = [frames[i] for i in sorted({0, len(frames) // 2, len(frames) - 1})] if frames else []
            proposal_path = self.output / f"proposal_{skill}_{attempt:02d}"
            prompt = ("Return JSON containing exactly version, pick, place. Increment the current version by one. "
                      "Fill or revise only the requested action using exactly its bounded numeric fields, "
                      "and copy the other action with no change. Read the independent physics feedback. "
                      "Use the demonstration and real camera frames for advisory context. "
                      "Pick must retain an opposed-finger grasp for the whole final 0.75 seconds. "
                      "Place must carry the held cube to the marked pad, release it and leave it stable.")
            try:
                if self.client:
                    candidate = self.client.propose(context, observed, proposal_path, hints, system_prompt=prompt)
                else:
                    from humanoid_skill_lab.exploration.local_vision import select
                    action = select(self.args.local_model,
                                    f"Choose the most promising new {skill} action using the actual trial "
                                    "feedback and camera observations. Prefer a successful grasp and safe stable "
                                    "placement. The options are bounded controller parameters in meters and seconds.",
                                    context, observed[::2] + hints, proposal_path, alternatives)
                    alternatives.remove(action)
                    candidate = {**self.program, "version": self.program["version"] + 1, skill: action}
                    save(proposal_path / "program.json", candidate)
                candidate = check_program(candidate)
                other = "place" if skill == "pick" else "pick"
                if (candidate["version"] != self.program["version"] + 1 or candidate[skill] is None
                        or candidate[other] != self.program[other]):
                    raise ValueError("Proposal must revise only the active skill")
            except ValueError as error:
                save(proposal_path / "invalid.json", {"error": str(error)})
                continue
            result, frames = self.run(candidate, f"development_{skill}")
            self.history.append(result)
            self.program = candidate
            if result["assessment"][selected]:
                return True, frames
        return False, frames

    def validate(self):
        knowledge = Knowledge()
        split = (((.004, .003), (.003, -.002)), ((-.004, .001), (-.004, .003)),
                 ((.002, -.004), (.001, .005)))
        for skill, preconditions, add, delete, contrasts in (
            ("pick", ["visible(cube)"], ["holding(right,cube)"], ["hand_free(right)"],
             (("--hide-marker", "block"),)),
            ("place", ["holding(right,cube)", "visible(pad)"], ["object_in_region(cube,pad)", "hand_free(right)"],
             ["holding(right,cube)"], (("--empty-grasp",), ("--hide-marker", "destination"))),
        ):
            mode = self.program if skill == "place" else {**self.program, "place": None}
            field = "pick_success" if skill == "pick" else "success"
            index = len(knowledge.rules)
            knowledge.propose({"skill": skill, "skill_version": self.program["version"],
                               "preconditions": preconditions, "add_effects": add, "delete_effects": delete,
                               "status": "candidate", "evidence": {}})
            results = []
            for source, goal in split:
                good, _ = self.run(mode, f"validation_{skill}", source=source, destination=goal)
                success = good["assessment"][field]
                knowledge.record(index, good["trial"], "validation", success)
                results.append(good)
            pairs = []
            for predicate, control in zip(preconditions, contrasts, strict=True):
                source, goal = split[0]
                absent, _ = self.run(mode, f"contrast_{skill}", source=source, destination=goal, contrast=control)
                present = results[0]
                key = "destination" if predicate == "visible(pad)" else "block"
                if predicate.startswith("visible"):
                    verified = (present["first_observation"][key] is not None
                                and absent["first_observation"][key] is None)
                else:
                    verified = ("lift" in present["assessment"]["gate_times_s"]
                                and "lift" not in absent["assessment"]["gate_times_s"])
                pairs.append({"condition": predicate, "only_changed_condition": verified,
                              "present_success": present["assessment"][field],
                              "absent_success": absent["assessment"][field], "split": "validation",
                              "present": present["trial"], "absent": absent["trial"]})
            try:
                knowledge.validate(index, pairs, 1.)
            except ValueError as error:
                knowledge.rules[index]["evidence"]["validation_blocker"] = str(error)
                knowledge.rules[index]["evidence"]["contrastive_trials"] = pairs
            knowledge.rules[index]["evidence"]["action_sha256"] = action_version(self.program, skill)["sha256"]
        return knowledge.snapshot()

    def execute(self):
        if self.args.revalidate_program:
            self.program = check_program(json.loads(self.args.revalidate_program.read_text()))
            if self.program["pick"] is None or self.program["place"] is None:
                raise ValueError("Revalidation requires complete pick and place actions")
            save(self.output / "revision_source.json", {
                "path": str(self.args.revalidate_program.resolve()),
                "sha256": digest(self.args.revalidate_program),
                "mode": "independent_revalidation_of_revised_program",
            })
            self.finish_validation()
            return
        if self.args.baseline:
            baseline_dir = self.args.baseline
            baseline = json.loads((baseline_dir / "evidence_index.json").read_text())
            if baseline["program"] != self.program or baseline["evidence_sha256"] != digest(
                    baseline_dir / "transfer_telemetry.npz"):
                raise ValueError("Resume requires the intact empty-program baseline")
            frames = sorted(baseline_dir.glob("head_*.png"))
            save(self.output / "reused_baseline.json", {"source": str(baseline_dir.resolve()), **baseline})
        else:
            baseline, frames = self.run(self.program, "empty_program")
        self.history.append(baseline)
        for skill in ("pick", "place"):
            learned, frames = self.learn(skill, frames)
            save(self.output / "candidate_program.json", self.program)
            if not learned:
                save(self.output / "status.json", {"status": "development_failed", "skill": skill})
                return
        self.finish_validation()

    def finish_validation(self):
        save(self.output / "candidate_program.json", self.program)
        knowledge = self.validate()
        save(self.output / "knowledge.json", knowledge)
        ready = all(rule["status"] == "validated" for rule in knowledge["rules"])
        save(self.output / "status.json", {"status": "validated" if ready else "validation_failed"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--splats", required=True, type=Path)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--llm-config", type=Path)
    models.add_argument("--local-model", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--revalidate-program", type=Path)
    parser.add_argument("--demonstration", action="append", type=Path, default=[])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--warp-physics", action="store_true")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.rounds < 1 or (args.baseline and args.revalidate_program):
        parser.error("Provide a single run directory name and a positive round budget")
    Acquisition(args).execute()


if __name__ == "__main__":
    main()
