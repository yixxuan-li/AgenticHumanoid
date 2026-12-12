"""Check saved panel cases, controller identities, controls and physical metrics."""

import argparse
from hashlib import sha256
import json
from collections import Counter

from iterate_reconstructed_lift import ROOT, digest, panel
from iterate_reconstructed_transfer import cases
from humanoid_skill_lab.evaluation.lift_curriculum import score


def read(root, panel):
    return tuple(
        json.loads((root / f"{panel}-{name}.json").read_text())
        for name in ("freeze", "summary")
    )


def verify_task(name, lock, report, identity):
    if (
        lock["lift"] != identity
        or lock["development"]
        or lock["cases"] != cases(name, False)
    ):
        raise ValueError(f"{name} is not the expected qualification panel")
    for path, checksum in lock["files"].items():
        if digest(ROOT / "scripts" / path) != checksum:
            raise ValueError(f"Changed source {path}")
    total, successes = Counter(), Counter()
    stops = 0
    for case, row in zip(lock["cases"], report["rows"], strict=True):
        if any(row[k] != v for k, v in case.items()) or row["status"] != "completed":
            raise ValueError(f"Invalid or missing trial for {case}")
        if row["control"]:
            expected = (
                {"no_feasible_corridor"}
                if row["control"] == "blocked"
                else (
                    {"handle_missing"}
                    if name == "cart"
                    else {"pregrasp:missing_object", "pregrasp:unobserved_support"}
                )
            )
            if (
                not row["passed"]
                or row["simulated_seconds"] != 0
                or row["reason"] not in expected
            ):
                raise ValueError(f"Failed control for {case}")
            stops += 1
            continue
        total[row["scene"]] += 1
        if not row["passed"]:
            continue
        if name == "cart":
            # The simulator additionally checks final tilt during the rollout.
            x, y, z = row["displacement_m"]
            valid = (
                row["right_steps"] > 0 and x >= 0.08 and abs(y) < 0.04 and abs(z) < 0.03
            )
        else:
            valid = (
                row["right_steps"] >= 40
                and row["left_steps"] >= 200
                and row["receiver_only_s"] >= 1
                and row["displacement_m"][2] >= 0.05
            )
        if not valid:
            raise ValueError(f"Physical evidence inconsistent for {case}")
        successes[row["scene"]] += 1
    expected = dict(
        successes=successes.total(),
        scheduled=total.total(),
        controls=stops,
        negative_stops=stops,
        errors=0,
        gate_passed=100 * successes.total() >= 85 * total.total(),
    )
    if any(report[k] != v for k, v in expected.items()) or not expected["gate_passed"]:
        raise ValueError(f"Invalid summary or failed threshold for {name}")
    return {scene: (successes[scene], n) for scene, n in total.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets", action="store_true", help="Also verify local simulation assets"
    )
    args = parser.parse_args()
    root = ROOT / "reports/reconstructed_lift"
    identity = None
    for stage in ("office", "transfer"):
        lock, report = read(root, "joint-" + stage)
        fingerprint = sha256(
            json.dumps(["joint", lock["sources"]], sort_keys=True).encode()
        ).hexdigest()
        if (
            lock["variant"] != "joint"
            or lock["identity"] != fingerprint
            or lock["cases"] != [case.fields() for case in panel(stage)]
        ):
            raise ValueError(f"Inconsistent freeze for {stage}")
        if args.assets:
            from iterate_reconstructed_lift import freeze

            if lock != freeze("joint", panel(stage)):
                raise ValueError(f"Changed simulation assets or code for {stage}")
        for path, checksum in lock["sources"].items():
            if path.endswith(".py") and digest(ROOT / path) != checksum:
                raise ValueError(f"Changed source {path}")
        identity = identity or lock["identity"]
        result = score(stage, report["rows"])
        if (
            not result["gate_passed"]
            or any(report[k] != v for k, v in result.items())
            or identity != lock["identity"]
            or identity != report["identity"]
        ):
            raise ValueError(f"Inconsistent or failed {stage} gate")
        print(stage, result)
    for task in ("cart", "handoff"):
        print(task, verify_task(task, *read(root, task + "-confirmation"), identity))


if __name__ == "__main__":
    main()
