# Dex3 one-handed box carrying

The simulator task is to grasp a rectangular box with the Dex3 right hand, lift it, walk a 0.8 m route while holding it, and release it fully inside the destination pad. The independent evaluator requires sustained contact, lift, held navigation, release, stable support, the full projected box footprint inside the pad, and safe contact and fall observations.

## Experiment design

Every trial used the Unitree G1 MuJoCo model with Dex3 hands (`g1_29dof_dex3.xml`). The box task uses the right Dex3 hand. This configuration applies to all 60 held-out trials and all 37 development, validation, and diagnostic trials.

The [full real-time replay](box_acquisition_refinement/dex3_box_transfer_full.mp4) shows held-out trial `empty_shift_0` with the 130 g box. The main view shows the humanoid in the reconstructed room, and the inset shows recorded head-camera RGB.

| Arm | Initial state |
| --- | --- |
| Empty program | No box-specific pick, carry, or place action. A pinned local vision-language model selects a bounded program from head RGB frames and evaluator feedback. |
| Cube-seeded | Starts from the existing contact-recovery cube program v9. The same simulator and box acceptance gates apply. |

Both arms use the existing right-hand motion primitives, ScaleBFM controller, task grammar, and head-mounted Gaussian RGB with independently rendered mesh depth. “From scratch” means starting with an empty skill program given that infrastructure. Acquisition trials include the empty start or seed probe and every proposed program trial. Validation counts include independent positive and precondition-control episodes. Frozen generalization trials are excluded from acquisition cost.

The program stores distinct pick, carry, and place parameter blocks. This allowed the placement repair to retain the existing grasp geometry, contact recovery and walking speed. The symbolic harness checks action hashes and version-bound rules, then grounds `pick(box)`, `carry(box)`, and `place(box,pad)` against the structured task. The planner and the independent physical evaluator must both report success in the frozen trials.

The acquisition box measures 65 × 50 × 40 mm and weighs 100 g. The geometry-and-mass shift measures 70 × 50 × 43 mm and weighs 130 g. Both conditions use the same reconstructed Japanese Modern scene and authored workcells with different object and pad positions. Mass and size are supplied in the task configuration for each object. These trials exercise transfer across layouts and object parameters within a single reconstruction.

The [initial design](box_acquisition_v1/design.json), [system and model versions](box_acquisition_v1/versions.json), [dependency manifest](box_acquisition_v1/dependencies.txt), and [refinement design](box_acquisition_refinement/design.json) record the splits, source hashes, scene assets, controller, and model snapshot. Per-episode records link to raw metrics, the head-camera evidence, and physical telemetry in the workspace. Proposal evidence includes model inputs, scored alternatives, and chosen actions.

## Initial acquisition

The empty run failed at grasp. The first selected program passed one of two development layouts, and the second passed both. Those five development episodes took 194.6 seconds of wall time and 166.0 seconds of simulated time. Positive validation passed one of three. The box remained held through all three walks, but missed complete pad containment on two releases. Their horizontal center errors along the workcell x axis were +48.5 and +44.0 mm. The three contrast cases disabled box visibility, grip, or pad visibility, respectively. The initial empty program therefore remained a candidate. [Initial measurements](box_acquisition_v1/summary.json)

The previously failed validation layouts became development evidence for the placement revision. Across those three replayed layouts, success rose from 1/3 to 3/3 and median final XY center error fell from 44.1 mm to 17.1 mm. A disjoint set of layouts was used for the revised program's positive validation.

The existing cube program passed both development probes with no LVLM proposals or parameter changes. It subsequently passed all three positive box validation trials and all three precondition controls. The harness recorded separate box evidence for the inherited program before allowing its use in a structured task. [Cube-seeded rules](box_acquisition_v1/seeded_knowledge.json)

The full-footprint gate matters for box work. The two cube-seeded releases that failed on the held-out layout had center errors of 29.8 and 29.7 mm, inside the benchmark's 45 mm center threshold. The projected box extended outside the pad in each case, so the physical evaluator rejected the placement and the symbolic task halted at `place`.

## Acquisition cost after placement refinement

The placement revision retained pick and carry and changed the lateral placement correction from 0 to −25 mm, as selected by the LVLM from the measured release error. All three diagnostic replays passed. The revised program was then tested on three fresh positive layouts and with three precondition controls. [Refinement evidence](box_acquisition_refinement/summary.json)

| Start | Development episodes | Model proposals | Development wall time | Development simulator time | Validation episodes | Total episodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty program plus placement refinement | 8 | 3 | 292.7 s | 268.4 s | 12 | 20 |
| Cube-seeded | 2 | 0 | 86.3 s | 68.2 s | 6 | 8 |

Cube seeding used 75% fewer development episodes and 75% less development simulator time. Including validation, it used 60% fewer completed episodes (8 versus 20). Development wall time includes model inference and parallel simulator runs. The model ran locally on the RTX 5090 with no hosted inference fees. Electricity and pre-existing controller, seed program, and benchmark construction costs are outside this measurement.

An initial seed validation launch exceeded GPU memory during concurrent rendering. The retry reused completed evidence and ran with a single worker. The aborted launch is retained in the log and excluded from completed-episode and simulation-time totals; the seed development wall time is the longer of the two parallel, completed trial durations.

## Frozen test results

| Start | Box | Full task success | Safe | Median final XY center error | First failure counts |
| --- | --- | ---: | ---: | ---: | --- |
| Empty program plus placement refinement | 65 × 50 × 40 mm, 100 g | 10/10 | 10/10 | 14.0 mm | None |
| Empty program plus placement refinement | 70 × 50 × 43 mm, 130 g | 10/10 | 10/10 | 12.7 mm | None |
| Cube-seeded | 65 × 50 × 40 mm, 100 g | 9/10 | 10/10 | 14.2 mm | release 1 |
| Cube-seeded | 70 × 50 × 43 mm, 130 g | 9/10 | 10/10 | 14.5 mm | release 1 |

The four conditions contain 40 completed frozen executions of the same task. 38 completed the full task and 40 passed the safety gate. Both frozen programs were tested without per-layout adaptation. The unchanged cube program missed pad containment on the same layout with both boxes.

Gate counts across the comparison were grasp 40/40, lift 40/40, held navigation 40/40, carry 40/40, release 38/40, stabilize 38/40.

The held-route screen found one usable cross-workcell configuration in the current reconstructed scenes. The box results therefore cover layout, geometry and mass reuse within one scene. [Cross-workcell route screen](extended_design/route_screen.json)

[Consolidated metrics](box_acquisition_metrics.json) · [Raw metrics and physical telemetry archive](box_acquisition_evidence.tar.gz) · [Initial acquisition evidence](box_acquisition_v1/summary.json) · [In-scene replay with head-camera inset](box_acquisition_refinement/box_carry_in_scene.mp4)

[Cube-seeded frozen test extension](box_acquisition_seeded_extension/summary.json)

## Reusing the box-specific placement action

The third program reused the cube program’s pick and carry and the validated box program’s place. This composition required no new model proposal. The two source programs' acquisition costs are recorded in the preceding comparison. The figures below measure incremental reuse.

The diagnostic replay of the cube program’s release failure passed. The composed program's final XY error on that replay was 21.8 mm. The separate shifted-box replay passed, with 16.6 mm final XY error.

The composition used 2 development episodes and 6 validation episodes. Its development took 72.8 seconds of wall time and 68.2 seconds of simulator time. The shifted-case diagnostic replay is recorded separately from the development and validation budget.

| Box | Full task success | Safe | Median final XY center error | First failure counts |
| --- | ---: | ---: | ---: | --- |
| 65 × 50 × 40 mm, 100 g | 10/10 | 10/10 | 13.0 mm | None |
| 70 × 50 × 43 mm, 130 g | 8/10 | 10/10 | 19.6 mm | release 2 |

On shifted-box release failures, the composed action overshot on the opposite side of the pad from the cube program’s original failure. The result shows that the box-specific lateral correction depends on the rest of the program and the box configuration. The successful nominal-box composition and its changed-box performance have separate empirical support.

These additional layouts are disjoint from the first comparison, the composition's development and validation layouts. [Composition evidence](box_acquisition_composed/summary.json)
