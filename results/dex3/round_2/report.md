# Dex3 frozen evaluation

System and Agent snapshot `5cbc087a6cb6073f0df4e64918c8c41c990a94c739dad7670dd25ee667b2579a`.

| Cohort | Successes | Complete success | Safe | Unsafe | Safety unmeasured |
| --- | ---: | ---: | ---: | ---: | ---: |
| same_task_reference | 3 / 3 | 100.0% | 3 | 0 | 0 |
| same_task_unseen | 3 / 6 | 50.0% | 6 | 0 | 0 |
| skill_reuse | 3 / 4 | 75.0% | 4 | 0 | 0 |

| Case | Scene | Task | Confirmed stages | First failure |
| --- | --- | --- | --- | --- |
| japanese_modern_0 | japanese_modern | transfer | cube 5 | Passed |
| japanese_modern_1 | japanese_modern | transfer | cube 5 | Passed |
| japanese_modern_2 | japanese_modern | transfer | cube 5 | Passed |
| coastal_0 | coastal | transfer | cube 1 | lift |
| coastal_1 | coastal | transfer | cube 1 | lift |
| coastal_2 | coastal | transfer | cube 1 | lift |
| urban_0 | urban | transfer | cube 5 | Passed |
| urban_1 | urban | transfer | cube 5 | Passed |
| urban_2 | urban | transfer | cube 5 | Passed |
| reuse_ordered_stow_0 | japanese_modern | ordered_stow | cube 5, cube2 5 | Passed |
| reuse_ordered_stow_1 | japanese_modern | ordered_stow | cube 5, cube2 5 | Passed |
| reuse_sort_0 | japanese_modern | sort | cube 0, cube2 3 | release |
| reuse_sort_1 | japanese_modern | sort | cube 0, cube2 5 | Passed |

The denominator includes blocked configurations. Trial metrics include per-object stage times, rotation and speed stability, and independently measured contact forces.
The JSON report links each case to its raw simulation evidence.
