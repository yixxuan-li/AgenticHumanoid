# Dex3 frozen evaluation

System and Agent snapshot `e9be5564c4c4e1079994bae5c832c55feb597b9f13fe158c18e05f0c7fcd4743`.

| Cohort | Successes | Complete success | Safe | Unsafe | Safety unmeasured |
| --- | ---: | ---: | ---: | ---: | ---: |
| same_task_reference | 0 / 1 | 0.0% | 1 | 0 | 0 |
| same_task_unseen | 2 / 7 | 28.6% | 6 | 0 | 1 |
| skill_reuse | 8 / 11 | 72.7% | 9 | 0 | 2 |

| Case | Scene | Task | Confirmed stages | First failure |
| --- | --- | --- | --- | --- |
| japanese_modern_transfer_0 | japanese_modern | transfer | cube 1 | lift |
| japanese_modern_cross_workcell_1 | japanese_modern | cross_workcell | cube 6 | Passed |
| japanese_modern_grasp_checkpoint_2 | japanese_modern | transfer | cube 5 | Passed |
| coastal_transfer_0 | coastal | transfer | cube 2 | carry |
| coastal_protect_blue_1 | coastal | sort | cube 5, cube2 0 | Passed |
| urban_transfer_0 | urban | transfer | cube 2 | carry |
| urban_sort_1 | urban | sort | cube 5, cube2 5 | Passed |
| freiburg1_room_transfer_0 | freiburg1_room | transfer | None | workcell_screen |
| freiburg2_desk_transfer_0 | freiburg2_desk | transfer | cube 5 | Passed |
| freiburg2_desk_transfer_1 | freiburg2_desk | transfer | cube 2 | carry |
| freiburg2_desk_sort_2 | freiburg2_desk | sort | cube 5, cube2 5 | Passed |
| freiburg2_desk_blue_then_red_3 | freiburg2_desk | ordered_stow | cube 1, cube2 5 | lift |
| freiburg2_desk_cross_workcell_4 | freiburg2_desk | cross_workcell | None | launch |
| freiburg3_long_office_household_transfer_0 | freiburg3_long_office_household | transfer | cube 5 | Passed |
| freiburg3_long_office_household_transfer_1 | freiburg3_long_office_household | transfer | cube 1 | lift |
| freiburg3_long_office_household_ordered_stow_2 | freiburg3_long_office_household | ordered_stow | cube 5, cube2 5 | Passed |
| freiburg3_long_office_household_protect_blue_3 | freiburg3_long_office_household | sort | cube 5, cube2 0 | Passed |
| freiburg3_long_office_household_grasp_checkpoint_4 | freiburg3_long_office_household | transfer | cube 5 | Passed |
| freiburg3_long_office_household_cross_workcell_5 | freiburg3_long_office_household | cross_workcell | None | launch |

The denominator includes blocked configurations. Trial metrics include per-object stage times, rotation and speed stability, and independently measured contact forces.
The JSON report links each case to its raw simulation evidence.
