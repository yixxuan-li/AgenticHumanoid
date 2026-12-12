"""Run stationary cart and handoff panels only after frozen lift qualification."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
from pathlib import Path
import traceback

from iterate_reconstructed_lift import ROOT, digest, write, freeze
from humanoid_skill_lab.evaluation.lift_curriculum import (
    panel,
    score,
    TRANSFER,
    OBJECTS,
)


def gate(root):
    for stage in ("office", "transfer"):
        result = json.loads((root / stage / "summary.json").read_text())
        manifest = freeze("joint", panel(stage))
        if (
            result["identity"] != manifest["identity"]
            or manifest != json.loads((root / stage / "freeze.json").read_text())
            or not score(stage, result["rows"])["gate_passed"]
        ):
            raise ValueError(
                f"Required {stage} lift gate did not pass with the current revision"
            )
    return manifest["identity"]


def cases(task, dev):
    scenes = TRANSFER[:1] if dev else TRANSFER
    objects = ("cart",) if task == "cart" else OBJECTS
    controls = ("hidden", "blocked") if task == "cart" else ("hidden",)
    offsets = ((0, 0),) if dev else ((-29, -35), (-24, 31), (23, -34), (31, 32))
    return [
        dict(scene=s, task=task, obj=obj, offset=list(xy), control=c)
        for s in scenes
        for xy, c in ([(xy, None) for xy in offsets] + [((0, 0), c) for c in controls])
        for obj in objects
    ]


def worker(args):
    from reconstructed_transfer_trial import trial

    folder, case = args
    try:
        result = trial(folder, **case)
        row = dict(**case, **result, status="completed")
    except Exception:
        folder.mkdir(exist_ok=True, parents=True)
        (folder / "error.log").write_text(traceback.format_exc())
        row = dict(**case, status="runtime_error", passed=False)
    write(folder / "result.json", row)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lift", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--development", action="store_true")
    p.add_argument("--task", choices=["cart", "handoff"], required=True)
    args = p.parse_args()
    identity = gate(args.lift)
    sources = [
        Path(__file__).resolve(),
        *(
            ROOT / "scripts" / s
            for s in [
                "joint_push.py" if args.task == "cart" else "joint_transfer.py",
                "reconstructed_transfer_trial.py",
                "evaluate_onboard_cart_push.py",
            ]
        ),
    ]
    scheduled = cases(args.task, args.development)

    def manifest():
        return dict(
            lift=identity,
            files={f.name: digest(f) for f in sources},
            cases=scheduled,
            development=args.development,
        )

    lock = manifest()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "freeze.json").exists() and json.loads(
        (root / "freeze.json").read_text()
    ) != lock:
        raise ValueError("New output directory required for changed inputs")
    write(root / "freeze.json", lock)
    work = []
    for i, case in enumerate(scheduled):
        folder = root / f"trial_{i:03}"
        if (folder / "result.json").is_file() and json.loads(
            (folder / "result.json").read_text()
        )["status"] == "completed":
            continue
        work.append((folder, case))
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for row in pool.map(worker, work):
            print(row, flush=True)
    if manifest() != lock or gate(args.lift) != identity:
        raise ValueError("Changed revision")
    rows = [
        json.loads((root / f"trial_{i:03}/result.json").read_text())
        for i in range(len(scheduled))
    ]
    visible = [r for r in rows if not r["control"]]
    controls = [r for r in rows if r["control"]]
    passes = sum(r["passed"] for r in visible)
    stops = sum(r["passed"] for r in controls)
    errors = sum(r["status"] != "completed" for r in rows)
    summary = dict(
        successes=passes,
        scheduled=len(visible),
        controls=len(controls),
        negative_stops=stops,
        errors=errors,
        gate_passed=not args.development
        and not errors
        and stops == len(controls)
        and passes * 100 >= 85 * len(visible),
    )
    write(root / "summary.json", dict(**summary, rows=rows))
    print(summary)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
