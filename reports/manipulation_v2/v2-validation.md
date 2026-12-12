# Humanoid manipulation V2 experiment

The run used `gpt-6.3-astra` and `warp_gaussian_rgb_mesh_depth`. The historical physical baseline is **13/24**. The tasks, objects and support conditions differ, so the two totals cannot establish a regression or improvement.

Each trial keeps one ScaleBFM mode throughout. Mode 0 supports locomotion only. Mode 1 supports manipulation without a pelvis command. Mode 2 supports both. Unsupported combinations, infrastructure errors and pending trials have no physical score. A completed stop before motion counts as an unsuccessful task. GPT judgments are independent and unknown judgments remain in the denominator.

## Free-standing validation

| Mode | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|
| 0 · Pelvis | 0/4 | 3/4 | 0/4 | 3 | 0 | 28 |
| 1 · Wrists | 0/24 | 12/24 | 0/24 | 24 | 4 | 4 |
| 2 · Pelvis and wrists | 0/30 | 15/30 | 0/30 | 29 | 2 | 0 |

| Task | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|
| bimanual carry | 0/8 | 0/8 | 0/8 | 8 | 0 | 4 |
| cart push | 0/8 | 0/8 | 0/8 | 8 | 0 | 4 |
| ground pickup | 0/8 | 0/8 | 0/8 | 8 | 0 | 4 |
| handoff | 0/2 | 0/2 | 0/2 | 2 | 6 | 4 |
| lift hold | 0/8 | 8/8 | 0/8 | 8 | 0 | 4 |
| locomotion | 0/8 | 6/8 | 0/8 | 6 | 0 | 4 |
| pick place | 0/8 | 8/8 | 0/8 | 8 | 0 | 4 |
| stationary grasp | 0/8 | 8/8 | 0/8 | 8 | 0 | 4 |

| Scene | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|
| coastal | 0/14 | 8/14 | 0/14 | 14 | 2 | 8 |
| japanese modern | 0/15 | 8/15 | 0/15 | 15 | 1 | 8 |
| office | 0/14 | 6/14 | 0/14 | 12 | 2 | 8 |
| urban | 0/15 | 8/15 | 0/15 | 15 | 1 | 8 |

| Object | Physical success | Motion started | GPT success | GPT unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|
| banana | 0/8 | 0/8 | 0/8 | 8 | 0 | 4 |
| can | 0/8 | 8/8 | 0/8 | 8 | 0 | 4 |
| carton | 0/10 | 8/10 | 0/10 | 10 | 6 | 8 |
| orange | 0/16 | 8/16 | 0/16 | 16 | 0 | 8 |

### Matched mode comparisons

| Task | Mode 0 | Mode 1 | Mode 2 |
|---|---:|---:|---:|
| bimanual carry | unsupported | 0/4 | 0/4 |
| cart push | unsupported | 0/4 | 0/4 |
| ground pickup | unsupported | 0/4 | 0/4 |
| handoff | unsupported | — | 0/2 |
| lift hold | unsupported | 0/4 | 0/4 |
| locomotion | 0/4 | unsupported | 0/4 |
| pick place | unsupported | 0/4 | 0/4 |
| stationary grasp | unsupported | 0/4 | 0/4 |

Median cumulative API latency was 25.30 s per trial. Median wall time was 38.82 s and median simulated time was 1.50 s.

No settled placements qualified for a precision estimate.

### Failure analysis

- 18 trials recorded `grasp:reacquire`.
- 14 trials recorded `observe:no_feasible_grasp`.
- 12 trials recorded `observe:no_feasible_corridor`.
- 6 trials recorded `Invalid task or unsafe stage sequence`.
- 5 trials recorded `fall`.
- 3 trials recorded `approach:reacquire`.
- 3 trials recorded `approach:alternate`.
- 2 trials recorded `observe:terminated`.
- 1 trial recorded `insufficient_directed_travel`.

24 trials crossed the fall threshold. 2 registered hand contact. 0 sustained a lift of at least 50 mm for one second.

## Reproduction

The freeze manifest records source and checkpoint digests. Each trial directory contains the combined camera video, current head frames, API logs, stage estimates, policy trace and independent physics samples when available.

```
.venv-skill-lab/bin/python scripts/evaluate_manipulation_v2.py --output /tmp/ah-v2-validation --validation --workers 3
```
