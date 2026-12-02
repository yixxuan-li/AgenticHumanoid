"""Freeze system versions, evaluate unseen scenes & overlapping skills, and log iterative gains/costs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.provenance import canonical_hash, digest
from humanoid_skill_lab.skills.dex3_transfer import check_program

OFFICE_SCENE = ROOT / "outputs/worldlabs_scene/scene.xml"
OFFICE_SPLATS = ROOT / "outputs/worldlabs_viewer/room.spz"
UNSEEN_SCENES = {
    "japanese_modern": ROOT / "outputs/dex3_comparison_v2/scenes/japanese_modern",
    "coastal": ROOT / "outputs/dex3_comparison_v2/scenes/coastal",
    "urban": ROOT / "outputs/dex3_comparison_v2/scenes/urban",
}


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def scene_args(scene_name):
    if scene_name == "office":
        return ["--scene", str(OFFICE_SCENE), "--splats", str(OFFICE_SPLATS)]
    folder = UNSEEN_SCENES[scene_name]
    return [
        "--scene", str(folder / "scene.xml"),
        "--splats", str(folder / "scene.spz"),
        "--workcell", str(folder / "workcell.json"),
    ]


def build_heldout_matrix():
    """Fixed held-out evaluation matrix across objects, horizons, task types, scenes, and controls."""
    cases = []
    # 1. Object coverage (Horizon 1 pick on office desk, 5 objects x 2 held-out seeds = 10 cases)
    for obj, distractor in (
        ("apple", "banana"),
        ("banana", "apple"),
        ("orange", "carton"),
        ("can", "orange"),
        ("carton", "can"),
    ):
        for seed in (301, 302):
            cases.append(dict(
                id=f"obj_pick_{obj}_s{seed}",
                cohort="object_coverage_h1",
                scene="office",
                task_type="pick",
                horizon=1,
                objects=[obj, distractor],
                seed=seed,
                control=None,
            ))

    # 2. Unseen scenes same task (Horizon 2 pick_place carton->tray across 4 scenes x 2 seeds = 8 cases)
    for scene in ("office", "japanese_modern", "coastal", "urban"):
        for seed in (401, 402):
            cases.append(dict(
                id=f"scene_place_{scene}_carton_s{seed}",
                cohort="unseen_scenes_same_task",
                scene=scene,
                task_type="pick_place",
                horizon=2,
                objects=["carton", "orange"],
                seed=seed,
                control=None,
            ))

    # 3. Overlapping skills & higher horizon (Horizon 2 pick_place across objects + Horizon 4 ordered_sort)
    for obj, distractor in (("apple", "carton"), ("orange", "can"), ("can", "apple")):
        for seed in (501, 502):
            cases.append(dict(
                id=f"overlap_place_{obj}_s{seed}",
                cohort="overlapping_h2_place",
                scene="office",
                task_type="pick_place",
                horizon=2,
                objects=[obj, distractor],
                seed=seed,
                control=None,
            ))

    for scene, objs, seed in (
        ("office", ["carton", "orange"], 601),
        ("office", ["apple", "carton"], 602),
        ("japanese_modern", ["carton", "orange"], 601),
    ):
        cases.append(dict(
            id=f"horizon4_sort_{scene}_{objs[0]}_{objs[1]}_s{seed}",
            cohort="horizon4_ordered_sort",
            scene=scene,
            task_type="ordered_sort",
            horizon=4,
            objects=objs,
            seed=seed,
            control=None,
        ))

    # 4. Negative controls (hidden object, empty grasp, hidden tray)
    cases.extend([
        dict(id="ctrl_hidden_object", cohort="controls", scene="office", task_type="pick",
             horizon=1, objects=["apple", "banana"], seed=301, control="hide_block"),
        dict(id="ctrl_empty_grasp", cohort="controls", scene="office", task_type="pick",
             horizon=1, objects=["apple", "banana"], seed=301, control="empty_grasp"),
        dict(id="ctrl_hidden_tray", cohort="controls", scene="office", task_type="pick_place",
             horizon=2, objects=["carton", "orange"], seed=401, control="hide_destination"),
    ])
    return cases


def run_case(case, program_path, output_dir, *, vision_snapshot=None, llm_config=None, bashrc=False, device="cuda"):
    trial_dir = output_dir / case["id"]
    metrics_path = trial_dir / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text())
        return summarize_trial(case, metrics, trial_dir, 0, cached=True)

    trial_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "scripts/run_pick.py"),
        "--tabletop", case["objects"][0],
        "--tabletop-task", case["task_type"],
        "--tabletop-objects", *case["objects"],
        "--transfer-program", str(program_path.resolve()),
        "--seed", str(case["seed"]),
        "--device", device,
        "--output", str(trial_dir.resolve()),
        *scene_args(case["scene"]),
    ]
    if vision_snapshot is not None:
        cmd.extend(["--vision-snapshot", str(vision_snapshot.resolve())])
    else:
        cmd.extend(["--llm-config", str(llm_config.resolve())])
        if bashrc:
            cmd.append("--bashrc")
    if case["control"] == "hide_block":
        cmd.extend(["--hide-marker", "block"])
    elif case["control"] == "hide_destination":
        cmd.extend(["--hide-marker", "destination"])
    elif case["control"] == "empty_grasp":
        cmd.append("--empty-grasp")

    t0 = time.monotonic()
    with (trial_dir / "run.log").open("w") as log:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    wall = time.monotonic() - t0
    metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
    return summarize_trial(case, metrics, trial_dir, proc.returncode, wall_override=wall)


def summarize_trial(case, metrics, trial_dir, returncode, *, cached=False, wall_override=None):
    cost = metrics.get("cost", {})
    wall = cost.get("wall_seconds", wall_override or 0.0)
    control_expected_gate = {
        "hide_block": "perception",
        "hide_destination": "perception",
        "empty_grasp": "grasp",
    }
    if case["control"]:
        passed_control = (
            returncode == 0
            and bool(metrics)
            and metrics.get("fall_detected") is False
            and not metrics.get("success", False)
            and metrics.get("first_failed_gate") == control_expected_gate[case["control"]]
        )
    else:
        passed_control = None

    return {
        **case,
        "returncode": returncode,
        "success": bool(metrics.get("success", False)),
        "control_passed": passed_control,
        "fall": metrics.get("fall_detected"),
        "safe": metrics.get("assessment", {}).get("safe", metrics.get("fall_detected") is False),
        "first_failed_gate": metrics.get("first_failed_gate", "runtime"),
        "distractor_preserved": metrics.get("distractor_preserved"),
        "retries": len(metrics.get("contact_retries", [])),
        "wall_seconds": float(wall),
        "simulated_seconds": float(cost.get("simulated_seconds", metrics.get("simulated_seconds", 0.0))),
        "perception_calls": int(cost.get("perception_calls", 0)),
        "perception_latency_seconds": float(cost.get("perception_latency_seconds", 0.0)),
        "perception_backend": metrics.get("perception_backend"),
        "perception_model": metrics.get("perception_model"),
        "metrics_path": str(trial_dir / "metrics.json"),
        "metrics_sha256": digest(trial_dir / "metrics.json") if (trial_dir / "metrics.json").is_file() else None,
        "cached": cached,
    }


def aggregate(rows):
    by_cohort = {}
    for row in rows:
        c = row["cohort"]
        bucket = by_cohort.setdefault(c, {"total": 0, "passed": 0, "safe": 0, "retries": 0, "failures": {}})
        bucket["total"] += 1
        ok = row["control_passed"] if row["control"] else row["success"]
        if ok:
            bucket["passed"] += 1
        else:
            gate = row["first_failed_gate"] or "unknown"
            bucket["failures"][gate] = bucket["failures"].get(gate, 0) + 1
        if row["safe"] and row["fall"] is False:
            bucket["safe"] += 1
        bucket["retries"] += row["retries"]

    non_ctrl = [r for r in rows if not r["control"]]
    ctrls = [r for r in rows if r["control"]]
    return {
        "total_trials": len(rows),
        "task_trials": len(non_ctrl),
        "task_passed": sum(1 for r in non_ctrl if r["success"]),
        "task_pass_rate": (sum(1 for r in non_ctrl if r["success"]) / len(non_ctrl)) if non_ctrl else 0.0,
        "controls_passed": sum(1 for r in ctrls if r["control_passed"]),
        "controls_total": len(ctrls),
        "safety_passed": sum(1 for r in rows if r["safe"] and r["fall"] is False),
        "total_wall_seconds": sum(r["wall_seconds"] for r in rows),
        "total_simulated_seconds": sum(r["simulated_seconds"] for r in rows),
        "total_perception_calls": sum(r["perception_calls"] for r in rows),
        "total_perception_latency_seconds": sum(r["perception_latency_seconds"] for r in rows),
        "by_cohort": by_cohort,
    }


def freeze_version(version_name, program, output_dir, *, vision_snapshot=None, llm_config=None, notes=""):
    program = check_program(program)
    output_dir.mkdir(parents=True, exist_ok=True)
    program_path = output_dir / "program.json"
    save_json(program_path, program)
    tracked_sources = [
        "scripts/run_pick.py",
        "humanoid_skill_lab/integrations/tabletop.py",
        "humanoid_skill_lab/perception/tabletop.py",
        "humanoid_skill_lab/perception/robot_visuals.py",
        "humanoid_skill_lab/perception/warp_scene.py",
        "humanoid_skill_lab/symbolic/openai_planner.py",
        "humanoid_skill_lab/skills/dex3_transfer.py",
    ]
    manifest = {
        "version": version_name,
        "notes": notes,
        "program_sha256": canonical_hash(program),
        "checkpoint_sha256": digest(ROOT / "checkpoints/scalebfm_m.pt"),
        "backend": "local_qwen3_vl" if vision_snapshot else "openai_api",
        "model": (
            vision_snapshot.resolve().name
            if vision_snapshot
            else json.loads(Path(llm_config).read_text()).get("model")
        ),
        "source_hashes": {rel: digest(ROOT / rel) for rel in tracked_sources},
        "scene_hashes": {
            "office": digest(OFFICE_SCENE),
            **{name: digest(folder / "scene.xml") for name, folder in UNSEEN_SCENES.items()},
        },
    }
    manifest["freeze_sha256"] = canonical_hash(manifest)
    save_json(output_dir / "freeze.json", manifest)
    return program_path, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--notes", default="")
    parser.add_argument("--vision-snapshot", type=Path)
    parser.add_argument("--llm-config", type=Path, default=ROOT / "humanoid_skill_lab/configs/llm.json")
    parser.add_argument("--bashrc", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cohorts", nargs="+", help="Optional subset of cohorts to run")
    args = parser.parse_args()

    program = json.loads(args.program.read_text())
    program_path, manifest = freeze_version(
        args.version,
        program,
        args.output,
        vision_snapshot=args.vision_snapshot,
        llm_config=args.llm_config,
        notes=args.notes,
    )
    cases = build_heldout_matrix()
    if args.cohorts:
        cases = [c for c in cases if c["cohort"] in set(args.cohorts)]

    rows = []
    for case in cases:
        row = run_case(
            case,
            program_path,
            args.output / "trials",
            vision_snapshot=args.vision_snapshot,
            llm_config=args.llm_config,
            bashrc=args.bashrc,
            device=args.device,
        )
        rows.append(row)
        print(
            f"[{args.version}] {row['id']}: success={row['success']} ctrl={row['control_passed']} "
            f"gate={row['first_failed_gate']} retries={row['retries']} wall={row['wall_seconds']:.1f}s",
            flush=True,
        )
        summary = {"freeze": manifest, "aggregate": aggregate(rows), "trials": rows}
        save_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
