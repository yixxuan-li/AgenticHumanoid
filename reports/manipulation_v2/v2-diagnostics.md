# Humanoid manipulation V2 experiment

The run used `gpt-6.3-astra` and `warp_gaussian_rgb_mesh_depth`. The historical physical baseline is **13/24**. The tasks, objects and support conditions differ, so the two totals cannot establish a regression or improvement.

Each trial keeps one ScaleBFM mode throughout. Mode 0 supports locomotion only. Mode 1 supports manipulation without a pelvis command. Mode 2 supports both. Unsupported combinations, infrastructure errors and pending trials have no physical score. A completed stop before motion counts as an unsuccessful task. GPT judgments are independent and unknown judgments remain in the denominator.

## Fixed-base diagnostics

| Mode | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|
| 0 · Pelvis | — | — | — | 0 | 0 | 0 |
| 1 · Wrists | 0/4 | 4/4 | 0/4 | 4 | 0 | 0 |
| 2 · Pelvis and wrists | 0/4 | 4/4 | 0/4 | 2 | 0 | 0 |

| Task | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|
| lift hold | 0/8 | 8/8 | 0/8 | 6 | 0 | 0 |

| Scene | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|
| office | 0/8 | 8/8 | 0/8 | 6 | 0 | 0 |

| Object | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|
| apple | 0/2 | 2/2 | 0/2 | 2 | 0 | 0 |
| banana | 0/2 | 2/2 | 0/2 | 1 | 0 | 0 |
| can | 0/2 | 2/2 | 0/2 | 2 | 0 | 0 |
| carton | 0/2 | 2/2 | 0/2 | 1 | 0 | 0 |

### Matched mode comparisons

| Task | Mode 0 | Mode 1 | Mode 2 |
|---|---:|---:|---:|
| lift hold | — | 0/4 | 0/4 |

Median cumulative API latency was 69.23 s per trial. Median wall time was 104.32 s and median simulated time was 6.77 s.

No settled placements qualified for a precision estimate.

### Failure analysis

- 3 trials recorded `approach:alternate`.
- 2 trials recorded `lift:alternate`.
- 2 trials recorded `insufficient_hold`.
- 1 trial recorded `lift:retry`.

0 trials crossed the fall threshold. 3 registered hand contact. 0 sustained a lift of at least 50 mm for one second.

## Reproduction

The freeze manifest records source and checkpoint digests. Each trial directory contains the combined camera video, current head frames, API logs, stage estimates, policy trace and independent physics samples when available.

```
.venv-skill-lab/bin/python scripts/evaluate_manipulation_v2.py --output /tmp/ah-v2-diagnostics --fixed --scene office --object apple can carton banana --task lift_hold --scalebfm-mode 1 2
```
