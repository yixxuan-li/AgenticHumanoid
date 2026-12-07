"""CLI to run whole-body mobile manipulation tasks (ground pick, bimanual carry, bimanual handoff >= 5 m)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.skills.wholebody_mobile import default_spec, run_mobile_manipulation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        required=True,
        choices=("ground_pick_5m", "bimanual_carry_5m", "bimanual_handoff_5m"),
    )
    parser.add_argument("--scene", default="coastal", choices=("coastal", "urban"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()

    spec = default_spec(args.task, args.scene)
    metrics = run_mobile_manipulation(spec, args.output, device=args.device, video=args.video)
    print(json.dumps(metrics, indent=2))
    if not metrics["success"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
