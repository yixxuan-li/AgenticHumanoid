"""Evaluate a frozen stationary lift revision and advance only on physical passes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import file_digest, sha256
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.evaluation.lift_curriculum import panel, score, select_revision


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def freeze(variant, cases):
    from reconstructed_lift_trial import assets

    files = [
        Path(__file__).resolve(), ROOT / "scripts/reconstructed_lift_trial.py",
        ROOT / "scripts/evaluate_reconstructed_manipulation.py",
        ROOT / "scripts/test_onboard_stationary_pick.py",
        ROOT / "scene_reconstruction/scalebfm.py", ROOT / "scene_reconstruction/spz.py",
        ROOT / "checkpoints/scalebfm_m.pt", ROOT / "checkpoints/scalebfm_m_metadata.json",
        ROOT / "humanoid_skill_lab/scenes/tabletop.xml",
        ROOT / "vendor/ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof_dex3.xml",
        *sorted(p for p in (ROOT / "humanoid_skill_lab").rglob("*.py") if "tests" not in p.parts),
    ]
    sources = {str(p.relative_to(ROOT)): digest(p) for p in files}
    fixtures = {}
    for name in sorted({c.scene for c in cases}):
        scene, splat, workcell = assets(name)
        for p in (scene, splat, workcell, scene.with_name("manifest.json")):
            if p:
                fixtures[str(p.relative_to(ROOT))] = digest(p)
    identity = sha256(json.dumps([variant, sources], sort_keys=True).encode()).hexdigest()
    return dict(variant=variant, identity=identity, sources=sources, fixtures=fixtures,
                cases=[c.fields() for c in cases], mode="joint" if variant == "joint" else 1, fixed_base=True,
                renderer="warp_gaussian_rgb_mesh_depth", task="lift_hold")


def worker(out, case, variant):
    from reconstructed_lift_trial import trial

    out.mkdir()
    try:
        result = trial(out, case.scene, case.obj, case.offset_mm, case.hidden, variant)
        return dict(**case.fields(), status="completed", **result)
    except Exception:
        (out / "error.log").write_text(traceback.format_exc())
        return dict(**case.fields(), status="runtime_error", passed=False)


def evaluate(root, stage, variant, workers, required_identity=None):
    cases = panel(stage)
    manifest = freeze(variant, cases)
    if required_identity and required_identity != manifest["identity"]:
        raise RuntimeError("Revision changed between panels")
    dest = root / stage
    dest.mkdir(exist_ok=True)
    lock = dest / "freeze.json"
    if lock.exists() and json.loads(lock.read_text()) != manifest:
        raise RuntimeError("Changed inputs require a fresh output directory")
    write(lock, manifest)
    rows = [None] * len(cases)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), max_tasks_per_child=None if variant == "joint" else 1) as pool:
        futures = {}
        for i, case in enumerate(cases):
            folder = dest / f"trial_{i:03}"
            result = folder / "result.json"
            if result.exists():
                row = json.loads(result.read_text())
                if row["status"] == "completed":
                    rows[i] = row
                    continue
            if folder.exists():
                retries = len(list(dest.glob(folder.name + ".retry*")))
                folder.rename(dest / f"{folder.name}.retry{retries}")
            futures[pool.submit(worker, folder, case, variant)] = (i, result)
        for future in as_completed(futures):
            i, path = futures[future]
            rows[i] = future.result()
            write(path, rows[i])
            print(stage, i, rows[i], flush=True)
    if freeze(variant, cases) != manifest:
        raise RuntimeError("Inputs changed during evaluation")
    report = score(stage, rows)
    write(dest / "summary.json", dict(**report, identity=manifest["identity"], rows=rows))
    print(report, flush=True)
    return report, manifest["identity"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    variants = ("baseline", "color", "surface", "geometry", "servo", "short_lift", "level", "center", "adaptive", "bidirectional", "joint")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--variant", choices=variants, default="joint")
    choice.add_argument("--compare", nargs="+", choices=variants,
                        help="Run matched development panels and qualify the best eligible revision")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--development", action="store_true", help="Stop before qualification")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    variant = args.variant
    identity = None
    if args.compare:
        reports = {}
        identities = {}
        for name in dict.fromkeys(args.compare):
            candidate = root / name
            candidate.mkdir(exist_ok=True)
            reports[name], identities[name] = evaluate(candidate, "development", name, args.workers)
        variant = select_revision(reports)
        write(root / "selection.json", dict(reports=reports, selected=variant, identities=identities))
        if variant is None:
            raise SystemExit("No revision passed the hidden controls")
        identity = identities[variant]
        if args.development:
            return
    stage = "development" if args.development else "office"
    report, identity = evaluate(root, stage, variant, args.workers, identity)
    if report["next_stage"] == "transfer":
        report, identity = evaluate(root, "transfer", variant, args.workers, identity)
    if report["errors"]:
        raise SystemExit("Incomplete panel. Rerun the same command to retry runtime errors.")
    if report["next_stage"] == "expanded_tasks":
        print("Eligible for separate cart push and bimanual transfer evaluations.")


if __name__ == "__main__":
    main()
