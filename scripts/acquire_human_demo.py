"""Acquire an advisory human demonstration via Wan 2.6 video/keyframe generation or local retrieval."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.exploration.demo_harness import acquire_task_demonstration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--reference-image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("auto", "generate_video", "generate_keyframe", "local"), default="auto")
    args = parser.parse_args()

    result = acquire_task_demonstration(
        args.task,
        args.scene,
        args.reference_image,
        args.output,
        mode=args.mode,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "acquisition_record.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "frames"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
