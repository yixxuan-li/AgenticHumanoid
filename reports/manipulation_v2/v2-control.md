# Humanoid manipulation V2 experiment

The run used `gpt-6.3-astra` and `warp_gaussian_rgb_mesh_depth`. The historical physical baseline is **13/24**. The tasks, objects and support conditions differ, so the two totals cannot establish a regression or improvement.

Each trial keeps one ScaleBFM mode throughout. Mode 0 supports locomotion only. Mode 1 supports manipulation without a pelvis command. Mode 2 supports both. Unsupported combinations, infrastructure errors and pending trials have no physical score. A completed stop before motion counts as an unsuccessful task. GPT judgments are independent and unknown judgments remain in the denominator.

## Hidden controls

1/1 stopped without motion or contact.

## Reproduction

The freeze manifest records source and checkpoint digests. Each trial directory contains the combined camera video, current head frames, API logs, stage estimates, policy trace and independent physics samples when available.

```
.venv-skill-lab/bin/python scripts/evaluate_manipulation_v2.py --output /tmp/ah-v2-control --fixed --hidden --scene office --object apple --task lift_hold --scalebfm-mode 1
```
