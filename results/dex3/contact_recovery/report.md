# Contact guided Dex3 grasp recovery

The frozen 40-trial run had 16 incomplete transfers. All 13 lift failures lacked opposing finger contact at the scheduled lift-to-carry boundary. Two of the three carry failures also lacked opposing contact there. The remaining carry failure retained contact at the boundary and lost it later. All 24 complete transfers retained opposing contact over the final six control samples before the boundary. These counts describe the recorded structured executions.

The frozen pick controller closes and lifts on a fixed timeline. Loss of contact can leave the arm following its lift reference after the cube has slipped. The symbolic dispatcher can detect that the pick effect failed at the boundary. The original skill had no way to recover from that outcome within the same episode.

The revised pick program checks simulated hand contact at the boundary. When the preceding six controller samples fail to show continuous opposing contact, it opens the hand, obtains a fresh RGB-D pose, and repeats the reach once with 20 mm more wrist setback and 10 mm less wrist height. The wrist trajectory begins from the measured wrist pose. The world and object states carry through the retry. The additional attempt takes 15 seconds of simulated time. The evaluator uses the existing grasp, lift, carry, release, stability and safety thresholds.

## Paired development replays

| Program | Complete transfers | Safety passes | Trials that retried |
| --- | ---: | ---: | ---: |
| Frozen baseline parameters | 2/6 | 6/6 | 0/6 |
| Contact recovery | 6/6 | 6/6 | 5/6 |

The development layouts were selected from the preceding benchmark to stress the failure mode. Both arms were rerun using the same physical transfer driver. One baseline success also triggered a retry with recovery enabled. The retry adds time even on some episodes that could otherwise complete. [Development configurations](development/design.json) · [Per-trial metrics](development/results.json)

## Fresh paired confirmation

| Program | Lift gate passes | Complete transfers | Safety passes | Trials that retried |
| --- | ---: | ---: | ---: | ---: |
| Frozen baseline parameters | 3/8 | 3/8 | 8/8 | 0/8 |
| Contact recovery | 8/8 | 7/8 | 8/8 | 5/8 |

The five baseline failures were all at lift. The recovery program converted four of them to complete transfers and passed lift and carry on the fifth. That case failed release with a final center error of 45.45 mm against a 45 mm acceptance radius. All three baseline successes completed with recovery enabled. [Fresh configurations](confirmation/design.json) · [Per-trial metrics](confirmation/results.json)

## Symbolic revalidation

The revised pick and place rules passed three independent positive trials each and three contrastive trials in total. A separate structured task dispatched the validated pick, retried once, then executed place and verified the terminal goal. [Validated rules](rule_validation/knowledge.json) · [Structured recovery replay](rule_validation/symbolic_recovery_metrics.json)

## Forty configuration replay

| Scene | Archived baseline | Recovery replay | Safety passes |
| --- | ---: | ---: | ---: |
| japanese_modern | 5/8 | 7/8 | 8/8 |
| coastal | 4/8 | 8/8 | 8/8 |
| urban | 6/8 | 8/8 | 8/8 |
| freiburg2_desk | 4/8 | 7/8 | 8/8 |
| freiburg3_long_office_household | 5/8 | 7/8 | 8/8 |
| total | 24/40 | 37/40 | 40/40 |

All 40 recovery trials passed lift. There were 16 one-retry episodes, 14 new successes relative to the archived result, and one archived success that failed on replay. The three incomplete transfers failed at carry once and stabilization twice. The two placement errors were 45.29 mm and 45.46 mm against the 45 mm acceptance radius.

The archived-success case failed during carry with the revised program even though it initiated no retry. A repeat with the baseline program also failed, at lift. This shows repeat variability in the same configuration. The 40-case comparison revisits the archived suite, including the six diagnostic layouts. The fresh paired comparison uses a separate set.

[Replay version and configuration](repeat40/freeze.json) · [Per-trial metrics](repeat40/metrics.json) · [Baseline variability replay](baseline_repeat_japanese_08_metrics.json)
