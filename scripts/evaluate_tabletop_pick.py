"""Run a frozen seed matrix and save the evidence for each tabletop command."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--llm-config",
        type=Path,
        default=ROOT / "humanoid_skill_lab/configs/llm.json",
        help="OpenAI API configuration for perception (default)",
    )
    parser.add_argument("--bashrc", action="store_true", help="Load OpenAI worker credentials from interactive bash startup")
    parser.add_argument("--vision-snapshot", type=Path, help="Optional local Qwen3-VL snapshot for perception ablation")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs=3, default=[201, 202, 203])
    parser.add_argument("--objects", nargs="+", default=["apple", "banana"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if len(set(args.seeds)) != 3 or min(args.seeds) < 0:
        parser.error("Provide three distinct nonnegative seeds")
    args.output.mkdir(parents=True, exist_ok=False)
    runner = Path(__file__).resolve().with_name("run_pick.py")
    backend = "local_qwen3_vl" if args.vision_snapshot else "openai_api"
    model_id = (
        args.vision_snapshot.resolve().name
        if args.vision_snapshot
        else json.loads(args.llm_config.read_text()).get("model")
    )
    rows = []
    for name in args.objects:
        for seed, control in [(seed, None) for seed in args.seeds] + [
            (args.seeds[0], "--hide-marker"),
            (args.seeds[0], "--empty-grasp"),
        ]:
            output = args.output / f"{name}_{seed}_{(control or 'pick').lstrip('-')}"
            output.mkdir()
            cmd = [
                sys.executable,
                str(runner),
                "--tabletop",
                name,
                "--seed",
                str(seed),
                "--device",
                args.device,
                "--output",
                str(output),
            ]
            if args.vision_snapshot is not None:
                cmd.extend(["--vision-snapshot", str(args.vision_snapshot.resolve())])
            else:
                cmd.extend(["--llm-config", str(args.llm_config.resolve())])
                if args.bashrc:
                    cmd.append("--bashrc")
            if control:
                cmd.extend([control, "block"] if control == "--hide-marker" else [control])
            with (output / "run.log").open("w") as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
            path = output / "metrics.json"
            metrics = json.loads(path.read_text()) if path.exists() else {}
            rows.append(
                dict(
                    object=name,
                    seed=seed,
                    control=control,
                    returncode=result.returncode,
                    success=metrics.get("success", False),
                    fall=metrics.get("fall_detected"),
                    wrong_object=metrics.get("distractor_preserved") is False,
                    first_failed_gate=metrics.get("first_failed_gate", "runtime"),
                    perception_backend=metrics.get("perception_backend", backend),
                    perception_model=metrics.get("perception_model", model_id),
                    metrics=str(path) if path.exists() else None,
                )
            )
            (args.output / "summary.json").write_text(
                json.dumps(dict(perception_backend=backend, perception_model=model_id, trials=rows), indent=2) + "\n"
            )
    passes = {
        name: sum(row["success"] for row in rows if row["object"] == name and not row["control"])
        for name in args.objects
    }
    control_gates = {"--hide-marker": "perception", "--empty-grasp": "grasp"}
    accepted = all(passed >= 2 for passed in passes.values()) and all(
        row["returncode"] == 0
        and row["metrics"]
        and row["fall"] is False
        and not row["wrong_object"]
        and (
            row["control"] is None
            or (not row["success"] and row["first_failed_gate"] == control_gates[row["control"]])
        )
        for row in rows
    )
    (args.output / "summary.json").write_text(
        json.dumps(
            dict(
                accepted=accepted,
                perception_backend=backend,
                perception_model=model_id,
                passes=passes,
                trials=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    sys.exit(0 if accepted else 1)


if __name__ == "__main__":
    main()
