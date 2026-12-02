"""Reserve Dex3 test configurations before running a frozen comparison."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "japanese_modern"
UNSEEN = ("coastal", "urban")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous-freeze", type=Path)
    args = parser.parse_args()
    reference = args.reference.resolve()
    output = args.output.resolve()
    if json.loads((reference / "status.json").read_text())["status"] != "accepted":
        parser.error("Reference acceptance must pass before generating the held-out split")
    output.mkdir(parents=True, exist_ok=False)
    study = ROOT / "outputs/house_skill_study"
    atlas = ROOT / "outputs/atlas_modern_houses_new"

    def scene(name):
        work = study / name
        if name == REFERENCE:
            directory, workcell = work / "native_scene", work / "native_workcell.json"
        else:
            proxy = work / "splat_collision_proxy"
            directory, workcell = proxy / "scene", proxy / "workcell.json"
        return {"mjcf": str(directory / "scene.xml"), "workcell": str(workcell),
                "splats": str(atlas / name / "splats/refinedSplats_2000000.spz")}

    scenes = {name: scene(name) for name in (REFERENCE, *UNSEEN)}
    revised = args.previous_freeze is not None
    offsets = (
        (((-.011, .009), (.008, .003)), ((.014, -.008), (-.008, .007)), ((.004, .014), (-.01, -.011)))
        if revised else
        (((.008, -.006), (-.005, .009)), ((-.008, .006), (.007, -.007)), ((.012, .004), (-.006, -.008)))
    )
    task = reference / "task_transfer/task.json"
    cases = []
    for name in (REFERENCE, *UNSEEN):
        identity = "same_task_reference" if name == REFERENCE else "same_task_unseen"
        for number, (source, destination) in enumerate(offsets):
            cases.append({"id": f"{name}_{number}", "cohort": identity, "scene": name,
                          "family": "transfer", "task": str(task), "source_offset": source,
                          "destination_offset": destination,
                          "workcell_index": 1 if revised and name != REFERENCE else 0})

    reversed_task = output / "reverse_order_task"
    protected_sort = output / "protect_red_sort_task"
    for task_dir, family, options in (
        (reversed_task, "ordered_stow", ("--first", "cube2")),
        (protected_sort, "sort", ("--goal-object", "cube2")),
    ):
        subprocess.run([sys.executable, str(ROOT / "scripts/generate_dex3_task.py"),
                        "--scene", scenes[REFERENCE]["mjcf"], "--program", str(reference / "program.json"),
                        "--knowledge", str(reference / "knowledge.json"), "--model", str(args.model.resolve()),
                        "--family", family, "--output", str(task_dir), *options], cwd=ROOT, check=True)
    for family, specification in (("ordered_stow", reversed_task / "task.json"),
                                  ("sort", protected_sort / "task.json")):
        for number, (source, destination) in enumerate(offsets[:2]):
            cases.append({"id": f"reuse_{family}_{number}", "cohort": "skill_reuse", "scene": REFERENCE,
                          "family": family, "task": str(specification),
                          "source_offset": source, "destination_offset": destination, "workcell_index": 0})
    config = {"program": str(reference / "program.json"), "knowledge": str(reference / "knowledge.json"),
              "acceptance": str(reference / "acceptance.json"), "model": str(args.model.resolve()),
              "scenes": scenes, "cases": cases}
    if revised:
        config["previous_freeze"] = str(args.previous_freeze.resolve())
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
