# Dex3 frozen evaluation

System and Agent snapshot `638ba7e219f41d158703c2f47119b2eede065ddf9753ebd0879bdcb43fb7d2da`.

| Cohort | Successes | Complete success | Safe | Unsafe | Safety unmeasured |
| --- | ---: | ---: | ---: | ---: | ---: |
| same_task_reference | 1 / 3 | 33.3% | 3 | 0 | 0 |
| same_task_unseen | 2 / 6 | 33.3% | 6 | 0 | 0 |
| skill_reuse | 2 / 4 | 50.0% | 4 | 0 | 0 |

| Case | Scene | Task | Confirmed stages | First failure |
| --- | --- | --- | --- | --- |
| japanese_modern_0 | japanese_modern | transfer | cube 5 | Passed |
| japanese_modern_1 | japanese_modern | transfer | cube 1 | lift |
| japanese_modern_2 | japanese_modern | transfer | cube 3 | release |
| coastal_0 | coastal | transfer | cube 5 | Passed |
| coastal_1 | coastal | transfer | cube 1 | lift |
| coastal_2 | coastal | transfer | cube 5 | Passed |
| urban_0 | urban | transfer | cube 2 | carry |
| urban_1 | urban | transfer | cube 0 | grasp |
| urban_2 | urban | transfer | cube 1 | lift |
| reuse_ordered_stow_0 | japanese_modern | ordered_stow | cube 0, cube2 5 | grasp |
| reuse_ordered_stow_1 | japanese_modern | ordered_stow | cube 0, cube2 5 | grasp |
| reuse_sort_0 | japanese_modern | sort | cube 0, cube2 5 | Passed |
| reuse_sort_1 | japanese_modern | sort | cube 0, cube2 5 | Passed |

The denominator includes blocked configurations. Trial metrics include per-object stage times, rotation and speed stability, and independently measured contact forces.
The JSON report links each case to its raw simulation evidence.
