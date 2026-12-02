# Dex3 frozen evaluation

System and Agent snapshot `840d622402403db2329d40117fa124af1c54aa9df93f1a0ab804a79a840dc2b7`.

| Cohort | Successes | Complete success | Safe | Unsafe | Safety unmeasured |
| --- | ---: | ---: | ---: | ---: | ---: |
| same_task_reference | 1 / 4 | 25.0% | 4 | 0 | 0 |
| same_task_unseen | 5 / 16 | 31.2% | 16 | 0 | 0 |

| Case | Scene | Task | Confirmed stages | First failure |
| --- | --- | --- | --- | --- |
| japanese_modern_02 | japanese_modern | transfer | cube 1 | lift |
| japanese_modern_04 | japanese_modern | transfer | cube 1 | lift |
| japanese_modern_06 | japanese_modern | transfer | cube 1 | lift |
| japanese_modern_08 | japanese_modern | transfer | cube 5 | Passed |
| coastal_02 | coastal | transfer | cube 1 | lift |
| coastal_04 | coastal | transfer | cube 1 | lift |
| coastal_06 | coastal | transfer | cube 1 | lift |
| coastal_08 | coastal | transfer | cube 2 | carry |
| urban_02 | urban | transfer | cube 5 | Passed |
| urban_04 | urban | transfer | cube 5 | Passed |
| urban_06 | urban | transfer | cube 5 | Passed |
| urban_08 | urban | transfer | cube 5 | Passed |
| freiburg2_desk_02 | freiburg2_desk | transfer | cube 1 | lift |
| freiburg2_desk_04 | freiburg2_desk | transfer | cube 1 | lift |
| freiburg2_desk_06 | freiburg2_desk | transfer | cube 2 | carry |
| freiburg2_desk_08 | freiburg2_desk | transfer | cube 2 | carry |
| freiburg3_long_office_household_02 | freiburg3_long_office_household | transfer | cube 1 | lift |
| freiburg3_long_office_household_04 | freiburg3_long_office_household | transfer | cube 1 | lift |
| freiburg3_long_office_household_06 | freiburg3_long_office_household | transfer | cube 1 | lift |
| freiburg3_long_office_household_08 | freiburg3_long_office_household | transfer | cube 5 | Passed |

The denominator includes blocked configurations. Trial metrics include per-object stage times, rotation and speed stability, and independently measured contact forces.
The JSON report links each case to its raw simulation evidence.
