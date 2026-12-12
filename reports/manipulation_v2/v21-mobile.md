# Humanoid manipulation V2 experiment

The run used `gpt-6.3-astra` and `warp_gaussian_rgb_mesh_depth`. The historical physical baseline is **13/24**. The tasks, objects and support conditions differ, so the two totals cannot establish a regression or improvement.

Each trial keeps one ScaleBFM mode throughout. Mode 0 supports locomotion only. Mode 1 supports manipulation without a pelvis command. Mode 2 supports both. Unsupported combinations, infrastructure errors and pending trials have no physical score. A completed stop before motion counts as an unsuccessful task. GPT judgments are independent and unknown judgments remain in the denominator.

## Free-standing validation

| Mode | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|
| 0 · Pelvis | 0/4 | 3/4 | 0/4 | 3 | 0 | 12 |
| 1 · Wrists | 0/12 | 9/12 | 0/12 | 12 | 0 | 4 |
| 2 · Pelvis and wrists | 0/16 | 12/16 | 0/16 | 16 | 0 | 0 |

| Task | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|
| bimanual carry | 0/8 | 6/8 | 0/8 | 8 | 0 | 4 |
| ground pickup | 0/8 | 6/8 | 0/8 | 8 | 0 | 4 |
| handoff | 0/8 | 6/8 | 0/8 | 8 | 0 | 4 |
| locomotion | 0/8 | 6/8 | 0/8 | 7 | 0 | 4 |

| Scene | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|
| coastal | 0/8 | 8/8 | 0/8 | 8 | 0 | 4 |
| japanese modern | 0/8 | 8/8 | 0/8 | 8 | 0 | 4 |
| office | 0/8 | 0/8 | 0/8 | 7 | 0 | 4 |
| urban | 0/8 | 8/8 | 0/8 | 8 | 0 | 4 |

| Object | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|
| banana | 0/8 | 6/8 | 0/8 | 8 | 0 | 4 |
| carton | 0/8 | 6/8 | 0/8 | 8 | 0 | 4 |
| orange | 0/8 | 6/8 | 0/8 | 8 | 0 | 4 |

### Matched mode comparisons

| Task | Mode 0 | Mode 1 | Mode 2 |
|---|---:|---:|---:|
| bimanual carry | unsupported | 0/4 | 0/4 |
| ground pickup | unsupported | 0/4 | 0/4 |
| handoff | unsupported | 0/4 | 0/4 |
| locomotion | 0/4 | unsupported | 0/4 |

Median cumulative API latency was 23.55 s per trial. Median wall time was 37.95 s and median simulated time was 1.50 s.

No settled placements qualified for a precision estimate.

### Failure analysis

- 12 trials recorded `grasp:reacquire`.
- 8 trials recorded `observe:no_feasible_corridor`.
- 5 trials recorded `approach:no_feasible_corridor`.
- 3 trials recorded `insufficient_directed_travel`.
- 3 trials recorded `transport:no_feasible_corridor`.
- 1 trial recorded `approach:reacquire`.

18 trials crossed the fall threshold. 0 registered hand contact. 0 sustained a lift of at least 50 mm for one second.

## Reproduction

The freeze manifest records source and checkpoint digests. Each trial directory contains the combined camera video, current head frames, API logs, stage estimates, policy trace and independent physics samples when available.

```
.venv-skill-lab/bin/python scripts/evaluate_manipulation_v2.py --output /tmp/ah-v21-mobile --validation --workers 2 --task handoff locomotion ground_pickup bimanual_carry
```
