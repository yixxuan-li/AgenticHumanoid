# Dex3 frozen evaluation

System and Agent snapshot `6ef34bd11a4d7c675c17fa7d3dd8071860b60926206765dbb0779823f0de1c80`.

| Cohort | Successes | Complete success | Safe | Unsafe | Safety unmeasured |
| --- | ---: | ---: | ---: | ---: | ---: |
| same_task_reference | 4 / 4 | 100.0% | 4 | 0 | 0 |
| same_task_unseen | 14 / 16 | 87.5% | 16 | 0 | 0 |

| Case | Scene | Task | Confirmed stages | First failure |
| --- | --- | --- | --- | --- |
| japanese_modern_01 | japanese_modern | transfer | cube 5 | Passed |
| japanese_modern_03 | japanese_modern | transfer | cube 5 | Passed |
| japanese_modern_05 | japanese_modern | transfer | cube 5 | Passed |
| japanese_modern_07 | japanese_modern | transfer | cube 5 | Passed |
| coastal_01 | coastal | transfer | cube 5 | Passed |
| coastal_03 | coastal | transfer | cube 5 | Passed |
| coastal_05 | coastal | transfer | cube 5 | Passed |
| coastal_07 | coastal | transfer | cube 5 | Passed |
| urban_01 | urban | transfer | cube 1 | lift |
| urban_03 | urban | transfer | cube 1 | lift |
| urban_05 | urban | transfer | cube 5 | Passed |
| urban_07 | urban | transfer | cube 5 | Passed |
| freiburg2_desk_01 | freiburg2_desk | transfer | cube 5 | Passed |
| freiburg2_desk_03 | freiburg2_desk | transfer | cube 5 | Passed |
| freiburg2_desk_05 | freiburg2_desk | transfer | cube 5 | Passed |
| freiburg2_desk_07 | freiburg2_desk | transfer | cube 5 | Passed |
| freiburg3_long_office_household_01 | freiburg3_long_office_household | transfer | cube 5 | Passed |
| freiburg3_long_office_household_03 | freiburg3_long_office_household | transfer | cube 5 | Passed |
| freiburg3_long_office_household_05 | freiburg3_long_office_household | transfer | cube 5 | Passed |
| freiburg3_long_office_household_07 | freiburg3_long_office_household | transfer | cube 5 | Passed |

The denominator includes blocked configurations. Trial metrics include per-object stage times, rotation and speed stability, and independently measured contact forces.
The JSON report links each case to its raw simulation evidence.
