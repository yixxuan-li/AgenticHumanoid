"""Select a bounded G1 push revision and evaluate the frozen program on new layouts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from humanoid_skill_lab.exploration.promotion import Registry, compare
from humanoid_skill_lab.integrations.screened_workcell import DEFAULT_STUDY, screened_workcell
from humanoid_skill_lab.provenance import canonical_hash
from humanoid_skill_lab.runner import write_json
from humanoid_skill_lab.skills.protocol import push_contract

BASELINE = "as_saved"
VARIANTS = ("hybrid_approach", "hybrid_approach_tuned")
SOURCE = ROOT / "skill_library/push_active_perception_20261126/skill.json"


def evaluate(root, split, seed, count, representations, device, workcell=None, workers=1):
    path = root / split
    command = [
        sys.executable, str(ROOT / "scripts/run_randomized_curriculum.py"),
        "--mode", "curriculum", "--split", split, "--seed", str(seed),
        "--count", str(count), "--horizon", "1", "--seconds", "35",
        "--independent-shapes", "--independent-distractors",
        "--representations", *representations, "--skill", str(SOURCE),
        "--output", str(path), "--device", device, "--workers", str(workers),
    ]
    if workcell:
        scene, placement = workcell
        command.extend(["--scene", str(scene), "--placement", *map(str, placement)])
    subprocess.run(command, check=True)
    return read_suite(path)


def read_suite(path):
    suite = json.loads((path / "suite.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    if summary["status"] != "completed" or len(summary["results"]) != len(suite["jobs"]):
        raise ValueError(f"Incomplete suite at {path}")
    for job, row in zip(suite["jobs"], summary["results"], strict=True):
        if canonical_hash(job) != row["job_sha256"] or job["id"] != row["id"]:
            raise ValueError(f"Result identity mismatch at {path}")
    return suite, summary


def reports(suite, summary, representation):
    return [
        {
            **row.get("metrics", {}),
            "success": row["success"],
            "physics_executed": row["physics_executed"],
            "configuration_sha256": canonical_hash(job["case"]["config"]),
        }
        for job, row in zip(suite["jobs"], summary["results"], strict=True)
        if row["representation"] == representation
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scene-study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--authored-reference", action="store_true", help="Replay the archived authored-tabletop experiment")
    args = parser.parse_args()
    root = args.output
    scene_names = {"development": "freiburg2_desk", "validation": "freiburg3_long_office_household",
                   "test": "freiburg1_room"} if not args.authored_reference else {}
    workcells = {split: screened_workcell(args.scene_study, name) for split, name in scene_names.items()}
    development, dev_summary = evaluate(root, "development", 41200, 8, (BASELINE, *VARIANTS), args.device,
                                       workcells.get("development"), args.workers)
    validation, val_summary = evaluate(root, "validation", 42200, 8, (BASELINE, *VARIANTS), args.device,
                                      workcells.get("validation"), args.workers)

    def development_rank(name):
        rows = reports(development, dev_summary, name)
        unsafe = sum(r.get("fallen", False) or r.get("timeout", False) or bool(r.get("forbidden_contacts")) for r in rows)
        return (sum(r["success"] for r in rows), -unsafe,
                -sum(r.get("final_target_distance_m", 10.) for r in rows))

    selected = max(VARIANTS, key=development_rank)
    candidates = {name: reports(validation, val_summary, name) for name in VARIANTS}
    validation_baseline = reports(validation, val_summary, BASELINE)
    decision = compare(candidates[selected], validation_baseline, minimum=4)
    tuning_decision = compare(candidates[VARIANTS[1]], candidates[VARIANTS[0]], minimum=4)
    program = next(job["program"] for job in validation["jobs"] if job["representation"] == selected)
    freeze = {
        "selected_on_development": selected,
        "development_ranks": {name: list(development_rank(name)) for name in VARIANTS},
        "validation_gate_vs_baseline": decision,
        "tuned_vs_untuned_validation_gate": tuning_decision,
        "program_sha256": canonical_hash(program),
        "program": program,
    }
    if scene_names:
        freeze["reconstructed_scene_by_split"] = scene_names
    freeze_path = root / "selection_before_test.json"
    if freeze_path.exists() and json.loads(freeze_path.read_text()) != freeze:
        raise ValueError("Resume would change the frozen selection")
    write_json(freeze_path, freeze)
    baseline_program = next(job["program"] for job in validation["jobs"] if job["representation"] == BASELINE)
    registry = Registry(root / "registry")
    knowledge = {"status": "candidate", "rules": []}
    registry.commit(baseline_program, knowledge, {"reason": "initial_baseline"}, initial=True)
    if decision["accepted"]:
        registry.commit(program, knowledge, decision)

    test_seed = 47200 if scene_names else 43200
    frozen, frozen_summary = evaluate(root, "test", test_seed, 12, (BASELINE, "rax_style_reobserve", selected),
                                      args.device, workcells.get("test"), args.workers)
    if any(job["program"] != program for job in frozen["jobs"] if job["representation"] == selected):
        raise ValueError("Test program differs from the frozen selection")
    frozen_rows = []
    for job, row in zip(frozen["jobs"], frozen_summary["results"], strict=True):
        events_path = root / "test" / row["id"] / "events.jsonl"
        events = [json.loads(line) for line in events_path.read_text().splitlines()] if events_path.exists() else []
        frozen_rows.append({
            **{key: row[key] for key in ("id", "case", "representation", "success", "status", "physics_executed", "job_sha256")},
            "task": job["case"]["config"]["task_scene"],
            "metrics": row.get("metrics"),
            "adaptive_decisions": [event for event in events if event.get("event") == "adaptive_decision"],
            "stage_timeouts": [event["stage"] for event in events if event.get("event") == "stage_timeout"],
        })
    result = {
        **freeze, "status": "completed", "model_calls": 0,
        "protocol_scope": ("Simulated G1 single-goal push in reconstructed rooms"
                           if scene_names else "Simulated G1 single-goal tabletop push; bounded adaptive stance and fresh camera pose capture"),
        "development": dev_summary["groups"], "validation": val_summary["groups"],
        "frozen_test": frozen_summary["groups"],
        "frozen_rows": frozen_rows,
    }
    write_json(root / "summary.json", result)
    write_json(root / "skill.json", program)
    write_json(root / "skill.contract.json", push_contract(program, {
        "status": "validation_accepted" if decision["accepted"] else "experimental",
        "episode_seconds": 35,
        "acquisition_type": "bounded_parameter_search",
        "frozen_test": frozen_summary["groups"][selected],
        "symbolic_rules_validated": False,
        "validation_scope": ("Authored workcells in three reconstructed rooms" if scene_names else
                             "Controlled tabletop benchmark; not the reconstructed room or real hardware"),
    }))
    write_json(root / "manifest.json", {
        "program_sha256": canonical_hash(program), "status": "completed",
        "skill_version": program["version"], "promotion": decision,
    })
    write_json(root / "evidence.json", result)


if __name__ == "__main__":
    main()
