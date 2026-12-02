"""Freeze and run the reference/unseen and skill-reuse Dex3 cohorts."""
import argparse
from collections import Counter
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.exploration.demonstration import load_demonstration_manifest
from humanoid_skill_lab.provenance import canonical_hash, digest
from humanoid_skill_lab.skills.dex3_transfer import check_program
from humanoid_skill_lab.symbolic.dex3_execution import transfer_operators
from scene_reconstruction.provenance import scene_fingerprint


FAMILIES = {"transfer", "sort", "ordered_stow", "cross_workcell"}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def git_revision(directory):
    return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"],
                                   text=True).strip()


def runtime_versions():
    packages = ("mujoco-core", "mujoco-warp", "warp-lang", "torch", "numpy", "scipy",
                "transformers", "huggingface-hub", "safetensors", "Pillow", "imageio-ffmpeg")
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            module = import_module(package.replace("-", "_"))
            versions[package] = module.__version__
    return {"python": sys.version.split()[0], "packages": versions}


def check_acceptance(path, knowledge, program):
    accepted = read(path)
    demos = [load_demonstration_manifest(item) for item in accepted["demonstrations"]]
    if not {"retrieved_video", "generated_keyframes"} <= {demo["kind"] for demo in demos}:
        raise ValueError("Reference acceptance requires both kinds of live advisory demonstrations")
    if set(accepted["runs"]) != FAMILIES:
        raise ValueError("Reference acceptance must cover all four task families")
    if not transfer_operators(knowledge, program, cross_workcell=True):
        raise ValueError("Frozen version requires validated operators")
    for family, metrics in accepted["runs"].items():
        record = read(metrics)
        if (record["settings"]["family"] != family or not record["success"]
                or record["physics"] != "MuJoCo Warp" or record["composition"]["status"] != "success"):
            raise ValueError(f"Reference {family} has no passing native Warp composition evidence")
        if not set(step["skill"] for step in record["composition"]["steps"]) <= {
                rule["skill"] for rule in knowledge["rules"] if rule["status"] == "validated"}:
            raise ValueError(f"Reference {family} used an unvalidated skill")
    return accepted


def case_identity(item):
    task = read(item["task"])
    return canonical_hash({
        "scene": item["scene"], "family": item["family"], "workcell_index": item.get("workcell_index", 0),
        "source": item["source_offset"], "destination": item["destination_offset"],
        "goals": sorted(task["goals"]), "ordered_goals": task.get("ordered_goals", []),
    })


def freeze(config, output):
    program = check_program(read(config["program"]))
    knowledge = read(config["knowledge"])
    acceptance = check_acceptance(config["acceptance"], knowledge, program)
    if (digest(config["program"]) != acceptance["program_sha256"]
            or digest(config["knowledge"]) != acceptance["knowledge_sha256"]):
        raise ValueError("Acceptance used a different program or knowledge snapshot")
    cases = config["cases"]
    ids = [item["id"] for item in cases]
    if len(set(ids)) != len(ids) or any(Path(identifier).name != identifier for identifier in ids):
        raise ValueError("Case IDs must be unique single path components")
    cohorts = {item["cohort"] for item in cases}
    expected = {"same_task_reference", "same_task_unseen"}
    if not config.get("same_task_only", False):
        expected.add("skill_reuse")
    if cohorts != expected:
        raise ValueError(f"Expected evaluation cohorts {sorted(expected)}")
    reference_names = {item["scene"] for item in cases if item["cohort"] == "same_task_reference"}
    unseen_names = {item["scene"] for item in cases if item["cohort"] == "same_task_unseen"}
    if reference_names & unseen_names:
        raise ValueError("Reference and unseen scene names overlap")
    task_hashes = {canonical_hash(read(item["task"])) for item in cases if item["cohort"] != "skill_reuse"}
    if len(task_hashes) != 1:
        raise ValueError("Reference and unseen cases must use the exact same task")
    if "previous_freeze" in config:
        previous = read(config["previous_freeze"])
        held_out = {case["configuration_sha256"] for case in previous["cases"]
                    if case["cohort"] != "same_task_reference"}
        if any(case_identity(item) in held_out for item in cases if item["cohort"] != "same_task_reference"):
            raise ValueError("Revised version must reserve fresh held-out cases")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "program.json", program)
    write(output / "knowledge.json", knowledge)
    write(output / "split.json", config)
    source_files = [path for directory in ("humanoid_skill_lab", "scene_reconstruction")
                    for path in (ROOT / directory).rglob("*")
                    if path.is_file() and "__pycache__" not in path.parts]
    source_files += [path for path in (ROOT / "vendor/ScaleBFM").rglob("*")
                     if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts]
    source_files += [ROOT / name for name in ("pyproject.toml", "uv.lock", "scripts/run_pick.py",
                    "scripts/acquire_dex3_transfer.py", "scripts/generate_dex3_task.py",
                    "scripts/recheck_dex3_reference.py", "scripts/prepare_dex3_comparison.py",
                    "scripts/benchmark_dex3_transfer.py")]
    source_hashes = {}
    for path in sorted(source_files):
        relative = str(path.relative_to(ROOT))
        copy = output / "source" / relative
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copy)
        source_hashes[relative] = digest(copy)
    model = Path(config["model"])
    scenes = {}
    for name, scene in config["scenes"].items():
        source_directory = Path(scene["mjcf"]).parent
        descriptor = scene_fingerprint(source_directory)
        saved = output / "scenes" / name
        saved.mkdir(parents=True)
        for name_in_scene in [*descriptor["files"], "photo_ownership.json", "atlas_export.json"]:
            path = source_directory / name_in_scene
            if path.is_file():
                destination = saved / name_in_scene
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
        shutil.copyfile(scene["splats"], saved / "scene.spz")
        shutil.copyfile(scene["workcell"], saved / "workcell.json")
        scenes[name] = {
            "original": scene, "mjcf": str(saved / "scene.xml"), "splats": str(saved / "scene.spz"),
            "workcell": str(saved / "workcell.json"), "scene_sha256": descriptor["sha256"],
            "splats_sha256": digest(saved / "scene.spz"), "workcell_sha256": digest(saved / "workcell.json"),
            "photo_ownership_sha256": digest(saved / "photo_ownership.json"),
        }
    saved_tasks = output / "tasks"
    saved_tasks.mkdir()
    frozen_cases = []
    for item in cases:
        saved_task = saved_tasks / f"{item['id']}.json"
        shutil.copyfile(item["task"], saved_task)
        frozen_cases.append({**item, "task": str(saved_task), "task_sha256": digest(saved_task),
                             "configuration_sha256": case_identity(item)})
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    for name in ("scalebfm_m.pt", "scalebfm_m_metadata.json"):
        shutil.copyfile(ROOT / "checkpoints" / name, checkpoints / name)
    snapshot = {
        "reference": acceptance, "source_commit": git_revision(ROOT), "source_files": source_hashes,
        "checkpoint_sha256": digest(checkpoints / "scalebfm_m.pt"),
        "metadata_sha256": digest(checkpoints / "scalebfm_m_metadata.json"),
        "model_revision": model.resolve().name, "model_sha256": digest(model / "model.safetensors"),
        "model_files": {path.name: digest(path) for path in sorted(model.iterdir()) if path.is_file()},
        "runtime": runtime_versions(), "scenes": scenes,
        "cases": frozen_cases,
        "program_sha256": digest(output / "program.json"),
        "knowledge_sha256": digest(output / "knowledge.json"),
        "args": {"physics": "MuJoCo Warp", "device": "cpu"},
    }
    write(output / "freeze.json", {**snapshot, "freeze_sha256": canonical_hash(snapshot)})


def run(output):
    snapshot = read(output / "freeze.json")
    seal = snapshot.pop("freeze_sha256")
    if canonical_hash(snapshot) != seal or snapshot["runtime"] != runtime_versions():
        raise ValueError("Frozen manifest or runtime changed")
    for relative, expected in snapshot["source_files"].items():
        if digest(output / "source" / relative) != expected:
            raise ValueError(f"Frozen source changed: {relative}")
    for relative in ("program", "knowledge"):
        if digest(output / f"{relative}.json") != snapshot[f"{relative}_sha256"]:
            raise ValueError(f"Frozen {relative} changed")
    if (snapshot["checkpoint_sha256"] != digest(output / "checkpoints/scalebfm_m.pt")
            or snapshot["metadata_sha256"] != digest(output / "checkpoints/scalebfm_m_metadata.json")):
        raise ValueError("Frozen controller changed")
    for scene in snapshot["scenes"].values():
        if (scene_fingerprint(Path(scene["mjcf"]).parent)["sha256"] != scene["scene_sha256"]
                or digest(scene["splats"]) != scene["splats_sha256"]
                or digest(scene["workcell"]) != scene["workcell_sha256"]
                or digest(Path(scene["mjcf"]).parent / "photo_ownership.json") != scene["photo_ownership_sha256"]):
            raise ValueError("Frozen scene or workcell changed")
    trials = []
    env = {key: value for key, value in os.environ.items() if not any(
        secret in key.upper() for secret in ("API_KEY", "API_TOKEN", "AUTH_TOKEN"))}
    for item in snapshot["cases"]:
        identifier = item["id"]
        if digest(item["task"]) != item["task_sha256"]:
            raise ValueError(f"Frozen task changed: {identifier}")
        scene = snapshot["scenes"][item["scene"]]
        limit = output / "trials" / identifier
        limit.mkdir(parents=True, exist_ok=True)
        result_path = limit / "result.json"
        if result_path.is_file():
            trials.append(read(result_path))
            continue
        result = {"id": identifier, "cohort": item["cohort"], "scene": item["scene"],
                  "family": item["family"], "success": False, "safe": None, "subgoals": {},
                  "operators": [], "first_failure": "launch"}
        if read(scene["workcell"])["status"] != "ready":
            result["first_failure"] = "workcell_screen"
        else:
            run_name = f"{output.name}/{identifier}"
            command = [sys.executable, "-u", str(output / "source/scripts/run_pick.py"), "--transfer",
                       "--warp-physics", "--scene", scene["mjcf"], "--splats", scene["splats"],
                       "--workcell", scene["workcell"], "--workcell-index", str(item.get("workcell_index", 0)),
                       "--run-name", run_name, "--checkpoint-dir", str(output / "checkpoints"),
                       "--transfer-program", str(output / "program.json"), "--knowledge",
                       str(output / "knowledge.json"), "--structured-task", item["task"],
                       "--family", item["family"], "--source-offset", *map(str, item["source_offset"]),
                       "--destination-offset", *map(str, item["destination_offset"])]
            with (limit / "run.log").open("w") as log:
                outcome = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            metrics = ROOT / "outputs/controller/pick" / run_name / "metrics.json"
            if outcome.returncode == 0 and metrics.is_file():
                record = read(metrics)
                object_reports = record.get("object_assessments", {"cube": record["assessment"]})
                gates = {name: assessment["gate_times_s"] for name, assessment in object_reports.items()}
                status = record["composition"]["status"]
                required = set(record.get("required_objects", object_reports))
                failed = [assessment["first_failed_gate"] for name, assessment in object_reports.items()
                          if name in required and not assessment["success"]]
                if any(not details["preserved"] for details in record.get("untouched_objects", {}).values()):
                    failed.append("object_disturbed")
                result.update(success=record["success"], safe=all(x["safe"] for x in object_reports.values()),
                              subgoals=gates, operators=[step["skill"] for step in record["composition"]["steps"]],
                              first_failure=None if record["success"] else next((x for x in failed if x), status),
                              metrics=str(metrics), metrics_sha256=digest(metrics))
        write(result_path, result)
        trials.append(result)
        summarize(output, trials, seal)
    summarize(output, trials, seal)


def summarize(output, trials, seal):
    cohorts = {}
    shared = {skill for item in trials if item["cohort"] == "same_task_reference"
              for skill in item["operators"]}
    for name in sorted({item["cohort"] for item in trials}):
        cohort = [item for item in trials if item["cohort"] == name]
        successes = sum(item["success"] for item in cohort)
        cohorts[name] = {
            "trials": len(cohort), "successes": successes, "full_success_rate": successes / len(cohort),
            "safe": sum(item["safe"] is True for item in cohort),
            "unsafe": sum(item["safe"] is False for item in cohort),
            "safety_unmeasured": sum(item["safe"] is None for item in cohort),
            "failure_stages": dict(Counter(item["first_failure"] for item in cohort if not item["success"])),
        }
    for item in trials:
        item["shared_reference_operators"] = sorted(shared.intersection(item["operators"]))
    write(output / "report.json", {"freeze_sha256": seal, "cohorts": cohorts, "trials": trials})
    lines = ["# Dex3 frozen evaluation", "", f"System and Agent snapshot `{seal}`.", "",
             "| Cohort | Successes | Complete success | Safe | Unsafe | Safety unmeasured |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, values in cohorts.items():
        lines.append(f"| {name} | {values['successes']} / {values['trials']} | "
                     f"{values['full_success_rate']:.1%} | {values['safe']} | {values['unsafe']} | "
                     f"{values['safety_unmeasured']} |")
    lines += ["", "| Case | Scene | Task | Confirmed stages | First failure |",
              "| --- | --- | --- | --- | --- |"]
    for item in trials:
        stages = ", ".join(f"{name} {len(gates)}" for name, gates in item["subgoals"].items())
        lines.append(f"| {item['id']} | {item['scene']} | {item['family']} | "
                     f"{stages or 'None'} | {item['first_failure'] or 'Passed'} |")
    lines += ["", "The denominator includes blocked configurations. Trial metrics include per-object "
              "stage times, rotation and speed stability, and independently measured contact forces.",
              "The JSON report links each case to its raw simulation evidence.", ""]
    (output / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    if args.config:
        freeze(read(args.config), args.output.resolve())
    if not args.freeze_only:
        run(args.output.resolve())


if __name__ == "__main__":
    main()
