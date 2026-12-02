# Dex3 results

[55-second in-scene replay](dex3_results_in_scene.mp4) with reconstructed rooms and recorded head-camera keyframes. The [workcell close-up](dex3_results.mp4) shows the same trials with room meshes hidden.

| Experiment | Version record | Metrics |
| --- | --- | --- |
| Baseline | [Round 1 freeze](round_1/freeze.json) | [Report](round_1/report.md) · [JSON](round_1/report.json) |
| Perception revision | [Round 2 freeze](round_2/freeze.json) | [Report](round_2/report.md) · [JSON](round_2/report.json) |
| Expanded task and scene suite | [Experiment freeze](extended/freeze.json) | [Summary](extended/summary.md) · [JSON](extended/metrics.json) |
| Repeated single-object transfer | [Experiment freeze](same_task_40/freeze.json) | [Report](same_task_40/report.md) · [JSON](same_task_40/metrics.json) |
| Contact-guided recovery | [Revalidated program](contact_recovery/rule_validation/candidate_program.json) | [Report and evidence](contact_recovery/report.md) |
| One-handed box acquisition and reuse | [System and model versions](box_acquisition_v1/versions.json) | [Report](box_acquisition_report.md) · [In-scene replay](box_acquisition_refinement/box_carry_in_scene.mp4) |

Each archive stores the version digest, skill program, validated rules and per-case
results. The freeze manifests retain the paths and hashes of the code, scene assets,
controller checkpoints and task definitions. The original snapshots and raw simulator
telemetry remain at the paths recorded in each archive.

The expanded suite reuses the Round 2 system and Agent. The [frozen case design](extended_design/config.json),
[scene screens](scene_screening/) and [held-route screen](extended_design/route_screen.json)
document the new configurations. A screened-out case has no physics or safety outcome.

[Symbolic harness and skill exploration](../../docs/DEX3_SYMBOLIC_HARNESS_AND_SKILL_EXPLORATION.md) describes the implementation and the wrist-offset experiment.
