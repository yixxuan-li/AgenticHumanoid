"""Compare empty-program and cube-seeded acquisition of one-handed box carrying."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.exploration.llm_worker import invoke_worker
from humanoid_skill_lab.provenance import digest
from humanoid_skill_lab.skills.dex3_transfer import action_version, check_program
from humanoid_skill_lab.symbolic.knowledge import Knowledge


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    pending = path.with_name(f".{path.name}.tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def profile(version, forward, height, speed, *, retry=False):
    pick = dict(forward_offset_m=forward, height_offset_m=height,
                lateral_offset_m=0., lift_m=.18, surface_fit=True)
    if retry:
        pick["contact_retry"] = dict(setback_delta_m=.015, height_delta_m=-.010)
    return dict(version=version, pick=pick,
                place=dict(release_clearance_m=.027, lateral_adjustment_m=0., carry_seconds=3.),
                carry=dict(speed_m_s=speed, settle_seconds=.4))


class Study:
    def __init__(self, args):
        self.args = args
        self.out = ROOT / "results/dex3" / args.name
        self.out.mkdir(parents=True, exist_ok=args.resume)
        self.scene = ROOT / "outputs/dex3_comparison_v2/scenes/japanese_modern"
        self.seed = check_program(read(ROOT / "results/dex3/contact_recovery/rule_validation/candidate_program.json"))
        self.env = {key: val for key, val in os.environ.items()
                    if not any(secret in key.upper() for secret in ("API_KEY", "API_TOKEN", "AUTH_TOKEN"))}
        self.dev = [((0., 0.), (0., 0.)), ((.006, -.008), (-.006, .006))]
        self.validation = [((-.006, .004), (.005, .003)), ((.003, .006), (-.002, -.005)),
                           ((-.004, -.006), (.003, -.003))]
        self.refinement_validation = [
            ((-.009, .008), (.006, .002)),
            ((.008, -.006), (-.004, .005)),
            ((.002, .009), (.007, -.004)),
        ]
        self.test = [((-.012, .011), (.010, -.007)), ((.013, -.012), (-.011, .009)),
                     ((.009, .012), (-.012, -.006)), ((-.011, -.010), (.009, .011))]
        self.additional_tests = [
            ((-.018,.017),(.013,-.011)), ((.019,-.019),(-.017,.013)),
            ((.020,.018),(-.017,-.016)), ((-.019,-.018),(.014,.017)),
            ((-.026,.009),(.019,-.006)), ((.027,-.009),(-.019,.008)),
        ]
        self.composition_test = [
            ((-.014, .019), (.014, -.015)), ((.015, -.016), (-.014, .012)),
            ((.017, .016), (-.015, -.013)), ((-.016, -.014), (.015, .014)),
            ((-.023, .013), (.018, -.010)), ((.022, -.014), (-.018, .011)),
            ((-.026, -.011), (.020, .009)), ((.025, .010), (-.020, -.009)),
            ((-.008, .024), (.009, -.016)), ((.010, -.022), (-.010, .016)),
        ]
        self.composition_validation = [
            ((-.008, .013), (.006, -.008)),
            ((.010, -.009), (-.006, .010)),
            ((.012, .008), (-.008, -.009)),
        ]
        design = {
            "box_size_m": args.size, "box_mass_kg": args.mass, "shift_size_m": args.shift_size,
            "shift_mass_kg": args.shift_mass, "development": self.dev, "validation": self.validation,
            "test": self.test, "seed": self.seed, "scene": str(self.scene),
            "additional_tests": self.additional_tests,
            "refinement_validation": self.refinement_validation,
            "composition_test": self.composition_test,
            "composition_validation": self.composition_validation,
            "parallel_workers": args.jobs,
            "checkpoint_sha256": digest(ROOT / "checkpoints/scalebfm_m.pt"),
            "source": {name: digest(ROOT / name) for name in (
                "scripts/run_pick.py", "humanoid_skill_lab/evaluation/dex3_transfer.py",
                "humanoid_skill_lab/perception/dex3_workcell.py", "humanoid_skill_lab/integrations/dex3_layout.py",
                "scripts/study_dex3_box_acquisition.py")},
        }
        design_path = self.out / "design.json"
        if args.resume:
            saved_design = read(design_path)
            for key in ("box_size_m", "box_mass_kg", "shift_size_m", "shift_mass_kg", "scene"):
                if saved_design[key] != json.loads(json.dumps(design[key])):
                    raise ValueError(f"Cannot resume with a changed {key}")
        else:
            save(design_path, design)

    def trial(self, label, program_path, pair, *, shift=False, contrast=(), knowledge=None):
        result_path = self.out / f"{label}_result.json"
        if self.args.resume and result_path.exists():
            row = read(result_path)
            if digest(Path(row["metrics"])) != row["metrics_sha256"]:
                raise ValueError(f"Raw metrics changed since {label} completed")
            print(label, "cached", row["success"], flush=True)
            return row
        source, destination = pair
        size = self.args.shift_size if shift else self.args.size
        mass = self.args.shift_mass if shift else self.args.mass
        command = [sys.executable, "-u", str(ROOT / "scripts/run_pick.py"), "--transfer", "--warp-physics",
                   "--family", "cross_workcell", "--scene", str(self.scene / "scene.xml"),
                   "--splats", str(self.scene / "scene.spz"), "--workcell", str(self.scene / "workcell.json"),
                   "--box-size", *map(str, size), "--box-mass", str(mass),
                   "--transfer-program", str(program_path), "--run-name", f"{self.args.name}/{label}",
                   "--source-offset", *map(str, source), "--destination-offset", *map(str, destination),
                   *contrast]
        if knowledge is not None:
            command.extend(("--knowledge", str(knowledge), "--structured-task", str(self.out / "task.json")))
        started = time.monotonic()
        log_path = self.out / f"{label}.log"
        if log_path.exists():
            log_path.rename(self.out / f"{label}.previous-{time.time_ns()}.log")
        with log_path.open("w") as log:
            subprocess.run(command, cwd=ROOT, env=self.env, stdout=log, stderr=subprocess.STDOUT, check=True)
        raw = ROOT / "outputs/controller/pick" / self.args.name / label / "metrics.json"
        metrics = read(raw)
        retry_events = metrics.get("contact_retries", [])
        departure = round((17. + 15. * len(retry_events)) / .02)
        arrival = departure * .02 + metrics["held_route"]["length_m"] / (
            read(program_path).get("carry") or {"speed_m_s": .12})["speed_m_s"] + (
            read(program_path).get("carry") or {"settle_seconds": 2.})["settle_seconds"]
        with np.load(raw.parent / "transfer_telemetry.npz") as telemetry:
            height = telemetry["position"][:, 2] - telemetry["position"][0, 2]
            held_at_departure = departure <= len(height) and bool(np.all(
                (height[departure - 6:departure] > .075)
                & telemetry["thumb_contact"][departure - 6:departure]))
        observations = metrics["visual_observations"]
        row = {"trial": label, "assessment": metrics["assessment"], "success": metrics["success"],
               "time_seconds": time.monotonic() - started, "simulated_seconds": metrics["simulated_seconds"],
               "metrics": str(raw), "metrics_sha256": digest(raw), "shape": metrics["box"],
               "retries": retry_events, "composition": metrics.get("composition"),
               "workcell_error_m": (np.asarray(metrics["final_prop_position_m"])
                                      - metrics["destination_m"]).tolist(),
               "observed": {
                   "visible(box)": any(x["block"] is not None for x in observations if x["time_s"] < 9),
                   "holding(right,box)": held_at_departure,
                   "visible(pad)": any(x["destination"] is not None for x in observations
                                       if abs(x["time_s"] - arrival) <= 1.),
               }}
        save(result_path, row)
        print(label, row["success"], row["assessment"]["first_failed_gate"], flush=True)
        return row

    def run_set(self, name, program, pairs, **kwargs):
        path = self.out / f"{name}_program.json"
        program = check_program(program)
        if self.args.resume and path.exists():
            if read(path) != program:
                raise ValueError(f"Cannot resume with a changed {name} program")
        else:
            save(path, program)
        with ThreadPoolExecutor(max_workers=self.args.jobs) as executor:
            rows = list(executor.map(lambda item: self.trial(f"{name}_{item[0]}", path, item[1], **kwargs),
                                     enumerate(pairs)))
        return rows

    def propose(self, prompt, context, images, name, choices):
        path = self.out / name
        if self.args.resume and (path / "response.json").is_file():
            selection = read(path / "response.json")["selected"]
            if selection not in choices:
                raise ValueError(f"Saved selection is outside the current search space for {name}")
            return selection
        if self.args.model is not None:
            from humanoid_skill_lab.exploration.local_vision import select

            return select(self.args.model, prompt, context, images, path, choices)
        payload = {
            **context,
            "prompt": prompt,
            "image_paths": [str(Path(image).resolve()) for image in images],
            "image_detail": "low",
            "alternatives": choices,
        }
        return invoke_worker(
            "select",
            payload,
            self.args.llm_config,
            path,
            bashrc=self.args.bashrc,
            inherit_credentials=not self.args.bashrc,
        )["selected"]

    def acquire(self, arm):
        started = time.monotonic()
        history, proposals = [], 0
        if arm == "empty":
            program = {"version": 0, "pick": None, "place": None, "carry": None}
            history.extend(self.run_set("empty_start", program, self.dev[:1]))
        else:
            program = self.seed
            cached = self.args.resume and all(
                (self.out / f"seed_reuse_{index}_result.json").exists() for index in range(len(self.dev)))
            history.extend(self.run_set("seed_reuse", program, self.dev))
            if all(row["success"] for row in history):
                elapsed = max(row["time_seconds"] for row in history) if cached else time.monotonic() - started
                return program, history, proposals, elapsed

        choices = [profile(1, forward, height, speed, retry=retry)
                   for forward, height in ((.10,.06), (.12,.06), (.14,.06), (.10,.07), (.12,.075), (.14,.075))
                   for speed, retry in ((.12, False), (.14, True))]
        for index in range(self.args.proposals):
            frame_paths = []
            for row in history[-2:]:
                frames = sorted(Path(row["metrics"]).parent.glob("head_*.png"))
                if frames:
                    frame_paths.append(frames[len(frames) // 2])
            selected = self.propose("Choose a bounded program for a complete safe box transfer. "
                              "Prioritize the first failed physical gate from the trial feedback.",
                              {"arm": arm, "box_size_m": self.args.size, "box_mass_kg": self.args.mass,
                               "task": "Use the right hand to grasp the rectangular box, carry it while walking "
                                       "0.8 m and release it fully on the cyan pad.",
                               "initial_program": program, "trial_feedback": history[-4:]},
                              frame_paths, f"{arm}_proposal_{index}", choices)
            choices.remove(selected)
            proposals += 1
            candidate = {**selected, "version": program["version"] + proposals}
            rows = self.run_set(f"{arm}_candidate_{index}", candidate, self.dev)
            history.extend(rows)
            if all(row["success"] for row in rows):
                return candidate, history, proposals, time.monotonic() - started
        return None, history, proposals, time.monotonic() - started

    def validate(self, arm, program):
        started = time.monotonic()
        positive = self.run_set(f"{arm}_validation", program, self.validation)
        controls = (
            ("hidden_box", ("--hide-marker", "block")), ("empty_hand", ("--empty-grasp",)),
            ("hidden_pad", ("--hide-marker", "destination")),
        )
        def control(case):
            marker, options = case
            return marker, self.run_set(f"{arm}_{marker}", program, self.validation[:1],
                                        contrast=options)[0]

        with ThreadPoolExecutor(max_workers=self.args.jobs) as executor:
            negatives = dict(executor.map(control, controls))

        contracts = {
            "pick": (["visible(box)"], ["holding(right,box)"], ["hand_free(right)"],
                     "lift", {"visible(box)": "hidden_box"}),
            "carry": (["holding(right,box)"], ["robot_at(destination)", "visible(pad)"],
                      ["robot_at(source)"], "held_navigation", {"holding(right,box)": "empty_hand"}),
            "place": (["holding(right,box)", "visible(pad)"],
                      ["object_in_region(box,pad)", "hand_free(right)"], ["holding(right,box)"],
                      "stabilize", {"holding(right,box)": "empty_hand", "visible(pad)": "hidden_pad"}),
        }
        knowledge = Knowledge()
        for skill, (requires, adds, deletes, gate, controls) in contracts.items():
            def passed(row):
                assessment = row["assessment"]
                if not assessment["safe"] or gate not in assessment["gate_times_s"]:
                    return False
                if skill == "pick":
                    return row["observed"]["holding(right,box)"]
                if skill == "carry":
                    return row["observed"]["visible(pad)"]
                return row["success"]

            index = len(knowledge.rules)
            knowledge.propose(dict(skill=skill, skill_version=program["version"], preconditions=requires,
                                   add_effects=adds, delete_effects=deletes, status="candidate", evidence={}))
            for row in positive:
                knowledge.record(index, row["trial"], "validation",
                                 passed(row) and all(row["observed"][fact] for fact in requires))
            contrasts = [dict(condition=fact, split="validation", only_changed_condition=(
                                  positive[0]["observed"][fact] and not negatives[label]["observed"][fact]
                                  and all(positive[0]["observed"][other] == negatives[label]["observed"][other]
                                          for other in requires if other != fact)),
                              present=positive[0]["trial"], absent=negatives[label]["trial"],
                              present_success=passed(positive[0]), absent_success=passed(negatives[label]))
                         for fact, label in controls.items()]
            rule = knowledge.rules[index]
            try:
                knowledge.validate(index, contrasts, 1.)
            except ValueError as error:
                rule["evidence"]["validation_blocker"] = str(error)
                rule["evidence"]["contrastive_trials"] = contrasts
            rule["evidence"]["action_sha256"] = action_version(program, skill)["sha256"]
        path = self.out / f"{arm}_knowledge.json"
        save(path, knowledge.snapshot())
        valid = all(rule["status"] == "validated" for rule in knowledge.rules)
        return path if valid else None, positive + list(negatives.values()), time.monotonic() - started

    def execute(self):
        save(self.out / "task.json", {"instruction": "Carry the rectangular box to the other workbench "
                                                    "and set it fully on the cyan pad.",
                                      "goals": ["object_in_region(box,pad)"], "ordered_goals": []})
        if self.args.refine_from:
            self.refine(self.args.refine_from)
            return
        if self.args.compose_from:
            self.compose(self.args.compose_from)
            return
        summary_path = self.out / "summary.json"
        result = read(summary_path) if self.args.resume and summary_path.exists() else {}
        for arm in ("empty", "seeded"):
            if arm in result or (self.args.arm and self.args.arm != arm):
                continue
            program, trials, proposals, seconds = self.acquire(arm)
            record = dict(acquisition_episodes=len(trials), proposals=proposals,
                          acquisition_wall_seconds=seconds,
                          acquisition_simulated_seconds=sum(row["simulated_seconds"] for row in trials),
                          development=trials, program=program)
            result[arm] = record
            if program is not None:
                knowledge, trials, seconds = self.validate(arm, program)
                record.update(validation=trials, validation_episodes=len(trials),
                              validation_wall_seconds=seconds, validated=knowledge is not None)
                if knowledge:
                    record["same_box"] = self.run_set(f"{arm}_same", program, self.test, knowledge=knowledge)
                    record["shifted_box"] = self.run_set(f"{arm}_shift", program, self.test, shift=True,
                                                        knowledge=knowledge)
            save(summary_path, result)

    def refine(self, previous):
        original = read(previous / "summary.json")
        source_design = read(previous / "design.json")
        comparison = {
            "box_size_m": list(self.args.size), "box_mass_kg": self.args.mass,
            "shift_size_m": list(self.args.shift_size), "shift_mass_kg": self.args.shift_mass,
            "test": json.loads(json.dumps(self.test)),
        }
        if any(source_design[key] != value for key, value in comparison.items()):
            raise ValueError("Refinement must preserve the boxes and frozen test layouts")
        original_validation = self.validation
        result = {}
        for arm, record in original.items():
            if self.args.arm and arm != self.args.arm:
                continue
            program = record["program"]
            if program is None:
                result[arm] = {"status": "no_program_from_acquisition"}
                continue
            if record.get("validated"):
                knowledge = previous / f"{arm}_knowledge.json"
                result[arm] = {"program": program, "proposals": 0, "prior_validated": True,
                               "same_box": record["same_box"] + self.run_set(
                                   f"{arm}_extra_same", program, self.additional_tests, knowledge=knowledge),
                               "shifted_box": record["shifted_box"] + self.run_set(
                                   f"{arm}_extra_shift", program, self.additional_tests,
                                   shift=True, knowledge=knowledge)}
                save(self.out / "summary.json", result)
                continue
            if not all(row["assessment"]["safe"] and "held_navigation" in row["assessment"]["gate_times_s"]
                       for row in record["validation"][:3]):
                result[arm] = {"status": "requires_grasp_or_carry_revision"}
                continue
            started = time.monotonic()
            feedback = record["validation"][:3]
            images = [sorted(Path(row["metrics"]).parent.glob("head_*.png"))[-1]
                      for row in feedback]
            choices = [{**program["place"], "lateral_adjustment_m": lateral}
                       for lateral in (-.012, -.018, -.025, -.032)]
            history = []
            for attempt in range(2):
                selected = self.propose("Revise placement only. Negative lateral adjustment moves "
                                  "the wrist left in the workcell. Use the horizontal error and physical gates.",
                                  {"failed_trials": [read(Path(row["metrics"]))["assessment"] for row in feedback],
                                   "box_minus_pad_m": [
                                       (np.asarray(read(Path(row["metrics"]))["final_prop_position_m"]) -
                                        read(Path(row["metrics"]))["destination_m"]).tolist() for row in feedback],
                                   "candidate_trials": history}, images,
                                  f"{arm}_place_proposal_{attempt}", choices)
                choices.remove(selected)
                revision = {**program, "version": program["version"] + attempt + 1, "place": selected}
                rows = self.run_set(f"{arm}_repair_{attempt}", revision, original_validation)
                history.extend(rows)
                if all(row["success"] for row in rows):
                    break
            result[arm] = result_arm = dict(program=revision, proposals=attempt + 1, development=history,
                                          refinement_wall_seconds=time.monotonic() - started,
                                          refinement_episodes=len(history))
            if all(row["success"] for row in rows):
                self.validation = self.refinement_validation
                knowledge, trials, seconds = self.validate(arm, revision)
                result_arm.update(validation=trials, validation_wall_seconds=seconds,
                                  validation_episodes=len(trials), validated=bool(knowledge))
                if knowledge:
                    pairs = self.test + self.additional_tests
                    result_arm["same_box"] = self.run_set(f"{arm}_same", revision, pairs, knowledge=knowledge)
                    result_arm["shifted_box"] = self.run_set(f"{arm}_shift", revision, pairs, shift=True,
                                                            knowledge=knowledge)
            save(self.out / "summary.json", result)
        save(self.out / "summary.json", result)

    def compose(self, source):
        revised = read(source / "summary.json")["empty"]
        if not revised["validated"]:
            raise ValueError("Composition requires a validated box place action")
        program = check_program({**self.seed, "version": self.seed["version"] + 1,
                                 "place": revised["program"]["place"]})
        started = time.monotonic()
        development = self.run_set("composed_development", program, [self.additional_tests[3], self.dev[0]])
        record = dict(program=program, development=development, proposals=0,
                      acquisition_wall_seconds=time.monotonic() - started,
                      source_actions={"pick": action_version(self.seed, "pick"),
                                      "carry": action_version(self.seed, "carry"),
                                      "place": action_version(revised["program"], "place")})
        summary_path = self.out / "summary.json"
        save(summary_path, record)
        if not all(row["success"] for row in development):
            return
        self.validation = self.composition_validation
        knowledge, trials, seconds = self.validate("composed", program)
        record.update(validation=trials, validation_wall_seconds=seconds, validated=bool(knowledge))
        save(summary_path, record)
        if knowledge:
            record["same_box"] = self.run_set("composed_same", program, self.composition_test, knowledge=knowledge)
            save(summary_path, record)
            record["shifted_box"] = self.run_set("composed_shift", program, self.composition_test,
                                                 shift=True, knowledge=knowledge)
            save(summary_path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--llm-config", type=Path, default=ROOT / "humanoid_skill_lab/configs/llm.json",
                        help="OpenAI API configuration for program selection (default)")
    parser.add_argument("--bashrc", action="store_true", help="Load OpenAI worker credentials from interactive bash startup")
    parser.add_argument("--model", type=Path, help="Optional local Qwen3-VL snapshot for ablation")
    parser.add_argument("--size", type=float, nargs=3, default=(.065, .05, .04))
    parser.add_argument("--mass", type=float, default=.10)
    parser.add_argument("--shift-size", type=float, nargs=3, default=(.070, .05, .043))
    parser.add_argument("--shift-mass", type=float, default=.13)
    parser.add_argument("--proposals", type=int, default=6, choices=range(1, 13))
    parser.add_argument("--jobs", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refine-from", type=Path)
    mode.add_argument("--compose-from", type=Path)
    parser.add_argument("--arm", choices=("empty", "seeded"), help="Run only the selected acquisition arm")
    parser.add_argument("--resume", action="store_true", help="Reuse completed trials in the same result directory")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.jobs < 1:
        parser.error("Choose a single result directory name and a positive worker count")
    Study(args).execute()


if __name__ == "__main__":
    main()
