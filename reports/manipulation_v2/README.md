# Humanoid manipulation V2 validation

The [V2.2 follow-up](v22-mobile.md) passed pelvis-only walking in three open scenes. All nine manipulation attempts stopped before contact.

## Earlier revisions

**Do not promote either revision.** The independent evaluator recorded 0/58 physical successes on the initial free-standing panel, 0/32 on the revised mobile panel and 0/8 in fixed-base lift diagnostics. The historical **13/24** physical baseline remains separate because the fixtures and task mix differ.

## Initial free-standing panel

Each scene used the same instructions, controller settings, GPT-6.3 Astra prompts and ScaleBFM medium checkpoint. Each rollout kept its assigned mode. Mode 0 supports locomotion only. Mode 1 lacks a pelvis reference and supports manipulation only. Mode 2 supports all eight tasks. A stop before motion counts as an unsuccessful task. Errors and unsupported pairs are excluded from physical scores.

| Mode | Physical success | Started motion | Falls | Contact | GPT success | GPT failure | Unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 · Pelvis | 0/4 | 3 | 3 | 0 | 0 | 1 | 3 | 0 | 28 |
| 1 · Wrists | 0/24 | 12 | 12 | 2 | 0 | 0 | 24 | 4 | 4 |
| 2 · Pelvis and wrists | 0/30 | 15 | 9 | 0 | 0 | 1 | 29 | 2 | 0 |

Median time per scored trial was 25.3 seconds in API calls, 38.8 seconds overall and 1.50 seconds of simulated motion.

Across the 58 scored cases, 28 stopped before motion. Of the 30 that moved, 24 fell. Only two recorded hand contact, and neither retained the payload for one second. A fall can coincide with a later reacquisition failure, so the terminal reason alone undercounts falls.

The original handoff prompt allowed a null relation. The plan validator rejected every such response before motion. The mobile revision explicitly asked for transfer onto the receiving hand. The receiving surface is a stationary proxy, so this study cannot establish a live hand-to-hand exchange.

## Matched mobile revision

The revised approach checked the calibrated range of leg flexion before rejecting a low target. Closing still required reach from the actual current posture. The locomotion controller refreshed its floor and clearance estimate every 80 ms, corrected the pelvis reference for height and reduced its forward magnitude. These changes were evaluated together. Their individual effects cannot be inferred from the transfer panel.

| Mode | Physical success | Started motion | Falls | Contact | GPT success | GPT failure | Unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 · Pelvis | 0/4 | 3 | 0 | 0 | 0 | 1 | 3 | 0 | 12 |
| 1 · Wrists | 0/12 | 9 | 9 | 0 | 0 | 0 | 12 | 0 | 4 |
| 2 · Pelvis and wrists | 0/16 | 12 | 9 | 0 | 0 | 0 | 16 | 0 | 0 |

Median time per scored trial was 23.5 seconds in API calls, 38.0 seconds overall and 1.50 seconds of simulated motion.

| Scene | Mode | Initial forward travel | Revised forward travel | Initial fall | Revised fall |
|---|---:|---:|---:|---|---|
| Office | 0 | 0.0 cm | 0.0 cm | False | False |
| Office | 2 | 0.0 cm | 0.0 cm | False | False |
| Coastal | 0 | -40.3 cm | -0.3 cm | True | False |
| Coastal | 2 | -40.2 cm | 4.2 cm | False | False |
| Urban | 0 | -43.6 cm | 10.4 cm | True | False |
| Urban | 2 | -62.6 cm | 4.0 cm | True | False |
| Japanese Modern | 0 | -61.9 cm | 5.9 cm | True | False |
| Japanese Modern | 2 | -55.8 cm | 4.6 cm | True | False |

None reached the required 25 cm of forward travel. The Office desk obstructed the forward view. In the other three scenes, both modes improved forward travel. The revised mode 2 stopped when the observed corridor became infeasible. The revised manipulation runs in Coastal, Urban and Japanese Modern all crossed the fall threshold. None reached a sustained lift. Further work should first test balance while reaching down and verify target visibility throughout approach.

## Fixed-base and negative controls

| Mode | Physical success | Started motion | Falls | Contact | GPT success | GPT failure | Unknown | Errors | Unsupported |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 · Wrists | 0/4 | 4 | 0 | 0 | 0 | 0 | 4 | 0 | 0 |
| 2 · Pelvis and wrists | 0/4 | 4 | 0 | 3 | 0 | 2 | 2 | 0 | 0 |

Median time per scored trial was 69.2 seconds in API calls, 104.3 seconds overall and 6.77 seconds of simulated motion.

The fixed-base study held the Office lift instruction constant except for target identity. It tested apple, can, carton and banana. The full free-standing panel paired tasks with specific shapes, so task and shape effects cannot be separated there. Japanese Modern was the fourth scene and was held out of initial Office development.

The hidden apple produced zero motion and no hand contact. In a separate development comparison, removing depth returns that matched the calibrated robot mesh allowed the wrist to proceed from a rejected grasp to closure. The hand missed the apple, and the run exposed a verification retry error. A regression test now ensures verification cannot issue a motion command.

In an empty-floor diagnostic, refreshing the floor normal and correcting the pelvis reference changed forward travel from −77.0 to 8.1 cm in mode 0 and from −48.4 to 5.9 cm in mode 2. These controller-only measurements motivated the transfer test and are excluded from its scores.

No end-to-end placement reached a qualifying settled release. Placement precision is therefore unavailable. Tests with synthetic depth and independent MuJoCo contacts exercise surface placement, containment, relative support, separation and settling. They do not demonstrate real transfer success. Unknown semantic outcomes include early aborts that never reached final verification. Summaries suppress pre-lift resting times and center distances. The original raw observations remain in the trial logs.

## Evidence

The local evidence directory `outputs/manipulation-v2-20261212/` retains per-trial logs, source snapshots, freeze manifests and synchronized videos. The audit checked the first and last video frames of 99 completed cases and verified that all 6,902 recorded controller updates used the assigned mode. Eleven CUDA texture allocation errors were retried serially with the original executable source digests and task inputs. Original failures remain in the evidence directory. The runner now gives each trial a fresh worker process.

See the [initial panel](v2-validation.md), [mobile revision](v21-mobile.md), [lift diagnostics](v2-diagnostics.md), [hidden control](v2-control.md) and [run instructions](../../docs/MANIPULATION_V2.md). Machine-readable summaries accompany these tables.
