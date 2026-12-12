"""Summarize frozen V2 experiments without mixing fixture types or imputing errors."""

import argparse
import json
import shlex
from collections import Counter
from pathlib import Path
from statistics import median


def ratio(rows, predicate):
    return f"{sum(bool(predicate(r)) for r in rows)}/{len(rows)}" if rows else "—"


def table(rows, label, groups):
    yield f"| {label} | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for name, select in groups:
        selected = [r for r in rows if select(r)]
        done = [r for r in selected if r["status"] == "completed"]
        counts = Counter(r["status"] for r in selected)
        physical = ratio(done, lambda r: r["physical_success"])
        motion = ratio(done, lambda r: r["simulated_s"] > 0)
        semantic = ratio(done, lambda r: r["semantic"] == "success")
        unknown = sum(r["semantic"] == "unknown" for r in done)
        errors = counts["runtime_error"] + counts["agent_error"]
        yield f"| {name} | {physical} | {motion} | {semantic} | {unknown} | {errors} | {counts['unsupported']} |"
    yield ""


def report(root):
    cases = json.loads((root / "summary.json").read_text())
    freeze = json.loads((root / "freeze.json").read_text())
    yield "# Humanoid manipulation V2 experiment"
    yield ""
    yield f"The run used `{freeze['model']}` and `{freeze['renderer']}`. The historical physical baseline is **13/24**. The tasks, objects and support conditions differ, so the two totals cannot establish a regression or improvement."
    yield ""
    yield "Each trial keeps one ScaleBFM mode throughout. Mode 0 supports locomotion only. Mode 1 supports manipulation without a pelvis command. Mode 2 supports both. Unsupported combinations, infrastructure errors and pending trials have no physical score. A completed stop before motion counts as an unsuccessful task. GPT judgments are independent and unknown judgments remain in the denominator."
    yield ""
    for fixed, heading in ((False, "Free-standing validation"), (True, "Fixed-base diagnostics")):
        rows = [c for c in cases if c["fixed"] == fixed and not c["hidden"]]
        if not rows:
            continue
        yield "## " + heading
        yield ""
        yield from table(
            rows,
            "Mode",
            [
                (f"{m} · {name}", lambda r, m=m: r["mode"] == m)
                for m, name in enumerate(("Pelvis", "Wrists", "Pelvis and wrists"))
            ],
        )
        for key in ("task", "scene", "object"):
            filtered = (
                rows if key != "object" else [r for r in rows if r["task"] not in ("locomotion", "cart_push")]
            )
            yield from table(
                filtered,
                key.title(),
                [
                    (name.replace("_", " "), lambda r, n=name, key=key: r[key] == n)
                    for name in sorted({r[key] for r in filtered})
                ],
            )
        yield "### Matched mode comparisons"
        yield ""
        yield "| Task | Mode 0 | Mode 1 | Mode 2 |"
        yield "|---|---:|---:|---:|"
        for task in sorted({c["task"] for c in rows}):
            values = []
            for mode in range(3):
                group = [r for r in rows if r["task"] == task and r["mode"] == mode]
                done = [r for r in group if r["status"] == "completed"]
                values.append(
                    "unsupported"
                    if group and all(c["status"] == "unsupported" for c in group)
                    else ratio(done, lambda r: r["physical_success"])
                )
            yield "| " + task.replace("_", " ") + " | " + " | ".join(values) + " |"
        yield ""
        done = [r for r in rows if r["status"] == "completed"]
        if done:
            timings = [median(r[k] for r in done) for k in ("api_s", "wall_s", "simulated_s")]
            yield "Median cumulative API latency was {:.2f} s per trial. Median wall time was {:.2f} s and median simulated time was {:.2f} s.".format(
                *tuple(timings)
            )
            yield ""
            placed = [
                r["placement_center_distance_m"]
                for r in done
                if r["max_hold_s"] >= 1.0
                and r["settled_s"] >= 0.25
                and r["placement_center_distance_m"] is not None
            ]
            yield (
                f"Median settled center distance was {median(placed):.3f} m over {len(placed)} trials."
                if placed
                else "No settled placements qualified for a precision estimate."
            )
            yield ""
        yield "### Failure analysis"
        yield ""
        failures = Counter(
            c.get("failure") or c["status"]
            for c in rows
            if c["status"] != "unsupported" and not c.get("physical_success")
        )
        for reason, count in failures.most_common():
            yield f"- {count} {'trial' if count == 1 else 'trials'} recorded `{reason}`."
        yield ""
        yield f"{sum(c['fell'] for c in done)} trials crossed the fall threshold. {sum(c['contact'] for c in done)} registered hand contact. {sum(c['max_hold_s'] >= 1 for c in done)} sustained a lift of at least 50 mm for one second."
        yield ""
    negative = [r for r in cases if r["hidden"] and r["status"] == "completed"]
    if negative:
        yield "## Hidden controls"
        yield ""
        yield (
            ratio(negative, lambda r: r["simulated_s"] == 0 and not r["contact"])
            + " stopped without motion or contact."
        )
        yield ""
    yield "## Reproduction"
    yield ""
    yield "The freeze manifest records source and checkpoint digests. Each trial directory contains the combined camera video, current head frames, API logs, stage estimates, policy trace and independent physics samples when available."
    yield ""
    yield "```"
    yield shlex.join([".venv-skill-lab/bin/python", *freeze["command"]])
    yield "```"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text("\n".join(report(args.root)) + "\n")
