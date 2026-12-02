# Extended Dex3 experiment

Experiment manifest `e9be5564c4c4e1079994bae5c832c55feb597b9f13fe158c18e05f0c7fcd4743`.
Controller and Agent match archived round 2 `5cbc087a6cb6073f0df4e64918c8c41c990a94c739dad7670dd25ee667b2579a`.

Cases include two-object sorting, both stowing orders, selective placement with an untouched cube, a secure-grasp checkpoint and cross-workcell transfer. Freiburg scenes use existing Atlas appearance and the corresponding local collision reconstruction. Workcell and held-route screens ran before simulation.

## By scene

| Group | Executed / scheduled | Full successes | Safety passes | First failures |
| --- | ---: | ---: | ---: | --- |
| japanese_modern | 3 / 3 | 2 | 3 | lift 1 |
| coastal | 2 / 2 | 1 | 2 | carry 1 |
| urban | 2 / 2 | 1 | 2 | carry 1 |
| freiburg1_room | 0 / 1 | 0 | 0 | workcell_screen 1 |
| freiburg2_desk | 4 / 5 | 2 | 4 | carry 1, held_route_screen 1, lift 1 |
| freiburg3_long_office_household | 5 / 6 | 4 | 5 | held_route_screen 1, lift 1 |

## By task family

| Group | Executed / scheduled | Full successes | Safety passes | First failures |
| --- | ---: | ---: | ---: | --- |
| transfer | 9 / 10 | 4 | 9 | carry 3, lift 2, workcell_screen 1 |
| cross_workcell | 1 / 3 | 1 | 1 | held_route_screen 2 |
| sort | 4 / 4 | 4 | 4 | — |
| ordered_stow | 2 / 2 | 1 | 2 | lift 1 |

The physics success denominator is the executed count. Blocked screens remain in the scheduled count and have no physical safety outcome.

Per-trial results and recorded metrics are in `trials/`. The evidence directory contains RGB-D frames, trajectory, robot states and contact telemetry.

## By task specification

| Task | Executed / scheduled | Full successes | Safety passes |
| --- | ---: | ---: | ---: |
| transfer | 7 / 8 | 2 | 7 |
| cross_workcell | 1 / 3 | 1 | 1 |
| grasp_checkpoint | 2 / 2 | 2 | 2 |
| protect_blue | 2 / 2 | 2 | 2 |
| sort | 2 / 2 | 2 | 2 |
| blue_then_red | 1 / 1 | 0 | 1 |
| ordered_stow | 1 / 1 | 1 | 1 |
