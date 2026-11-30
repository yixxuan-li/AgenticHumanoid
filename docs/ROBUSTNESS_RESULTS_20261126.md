# Skill robustness results — 26 November 2026

The current push representation is **not robust across the tested starts and
objects**. A guarded, agent-refined single-goal skill improved on its validation
baseline and passed 3/12 frozen tests. Frame changes alone did not solve contact,
reachability or perception failures. Longer ordered pushes have not established
a reusable composed capability.

The completed study records **453 physics episodes**, including replays,
development/validation, control probes and superseded diagnostics; this is not
453 independent test layouts. Stage-program exploration used **14 model calls**
with 724,922 reported tokens. Reconstruction service operations are separate.

The [protocol](ROBOT_SKILL_PROTOCOL.md), [saved packages](../skill_library/README.md),
[machine-readable evidence](../reports/skill_coverage_20261126.json) and
[paired audit figure](../reports/skill_representation_audit_20261126.png) are saved
in this repository. Detailed local rollouts, measured scenes, downloads, source
snapshots and model-call records are in `outputs/robustness_20261125/` (ignored
by Git). That directory must be retained separately to reproduce the evidence;
the maintained aggregate alone does not contain the large assets.

The [source/mesh appearance comparison](../reports/skill_scene_review_20261126.png)
shows the reconstructed captures, including their holes and blur.

## What was varied and measured

The curriculum varies robot position independently of the table/workcell:
up to ±12 cm forward, ±8 cm lateral and ±0.5 rad heading, alongside whole-scene
translations and rotations. It samples six known upright box/cylinder geometries,
object yaw ±0.25 rad, mass 0.08–0.24 kg, friction 0.25–0.65, object/goal positions
and up to three nonoverlapping distractors. These are sampled ranges, not a
certified operating envelope. The JSON report records actual sampled ranges.

Tasks contain one, two or three continuous pushes of the same object through
ordered regions. Intermediate full-footprint containment must last 0.2 s;
final containment and at least 10 cm hand clearance must last 1 s. The independent
physics evaluator also rejects falls, forbidden contacts and distractor movement
over 2 cm. Stages finishing does not count as task success. No object teleport or
physics reset occurs between subtasks.

## Paired representation diagnostic

Each representation ran the same 12 layouts. The frozen-source repeat reproduced
the same results; it is a replay of the same layouts, not 48 additional independent
samples.

| Representation | Whole-workcell transforms | Independent robot/object/goal changes | Total |
| --- | ---: | ---: | ---: |
| World axes | 1/4 | 0/8 | 1/12 |
| Robot start frame | 4/4 | 0/8 | 4/12 |
| Observed live goal frame | 0/4 | 1/8 | 1/12 |
| Goal frame with bounded pose memory | 0/4 | 2/8 | 2/12 |

The robot start frame fixes the whole-workcell transform cases in this diagnostic,
but fails every independent-start/goal case. The goal-frame variants are authored
representation candidates with the historical contact offsets; their results do
not establish that goal-relative representations are inherently worse. Covariance
of commands does not guarantee reachable hand motion or sustained object contact.

Authored stand, reach and body-height control baselines each passed 8/8 separate
randomized-start probes. A 0.30 rad turn probe achieved 0.285 rad with 0.018 rad
final orientation error and no forbidden contact. These establish limited control
feasibility; they are not learned manipulation success.

## Agent exploration and skill evolution

The initial exploration used two model calls per horizon (six total). Frozen
success was 1/6, 0/6 and 0/6 for one-, two- and three-goal tasks. No proposed
revision was promoted. Invalid schemas and failed physical attempts remain saved.

A separate active-perception study used four model calls and 62 development/
validation episodes. It added guarded fresh-pose acquisition, bounded body scans
and learned contact offsets. Evolution modifies stage programs while the
ScaleBFM controller weights remain frozen. Later proposals that regressed on validation were
rejected. A fresh process revalidated the selected candidate on six paired cases:
baseline 0/6, candidate 2/6. The frozen selected snapshot then passed **3/12** new
test cases with no test feedback used for tuning.

The saved package is
[`push_active_perception_20261126`](../skill_library/push_active_perception_20261126/).
Its contract, immutable program, validation evidence and per-case coverage are
included. Pose snapshots preserve measurement timestamps and expire; stored
memory never implies current visibility. Unknown poses must not allow a blind
reach. The protocol additionally records frames, input bindings, deadlines,
initial checks, stopping behavior and independent success criteria.

In that frozen test, heading offsets ≤0.1 rad scored 3/6; offsets >0.1 rad scored
0/6. Start translation ≤4 cm scored 2/6, versus 1/6 above 4 cm. Each geometry has
only two observations. These slices overlap and other variables change together;
they support further investigation, not causal claims or an operating envelope.

Two follow-up transfer studies initialize longer programs from the selected
single-goal contact sequence, reobserve each phase and add authored 10/20 cm root
advances. Each allows two model calls, three development cases, four validation
cases and six frozen test cases. Seeds and geometry scheduling change, so these
are not matched ablations against the initial studies. A separate frozen
single-goal cohort balances all six geometries and independently randomizes
distractor count to remove that coupling within this additional cohort. The
long-task schedules still use two/three distractors for two/three goals, so their
scores do not isolate the effect of horizon from clutter or other changed factors.

That separate frozen cohort (seed 38100) completed **3/12**, with zero new model
calls or tuning. It covers two cases per geometry and samples 0–3 distractors
within the single-goal task. Its heading-offset slices scored 2/5 at ≤0.1 rad and
1/7 above 0.1 rad, reinforcing that the earlier 0/6 is not a universal failure
threshold. These cohorts and their metrics remain separate in
`postselection_evidence.json` in the selected package.

Both transfer studies completed 24 exploration episodes and two model calls;
neither promoted a new revision. The two-goal proposals showed no success
improvement; the three-goal proposals failed the improvement and safety/timeout
gates respectively.

| Transferred task | Frozen full-task success | Ordered partial progress |
| --- | ---: | --- |
| Two goals | 0/6 | Four reached no region; two reached only the first |
| Three goals | 0/6 | Four reached no region; two reached only the first |

All 12 frozen stage programs terminated without forbidden contact. Termination
and safety alone cannot certify their declared task effects. The programs,
rejected proposals, contracts and per-case coverage are saved as
[experimental ordered pushes](../skill_library/experimental_ordered_push_20261126/),
explicitly labeled **unvalidated baselines**.

## Three downloaded indoor captures

Downloaded the RGB videos and original RGB-D/mocap archives for TUM
`freiburg1_room`, `freiburg2_desk` and `freiburg3_long_office_household`.
Public URLs, file sizes and SHA-256 hashes are included in the JSON evidence.
These are three captures, not three independent households. Source: the
[official TUM dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset),
[downloads](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) and
[file formats/calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats).
Attribution: Sturm, Engelhard, Endres, Burgard and Cremers, IROS 2012; CC BY 4.0.

Native Atlas splats were downloaded and rendered for appearance review. Atlas
mesh extraction returned HTTP 402; no repeated mesh submissions were attempted.
Local TSDF meshes and merged surface-voxel colliders were instead built from the
original metric sensor depth and mocap poses. Preferred physics exports are each
capture's `metric_scene/`, with MuJoCo XML and USD. Native splat coordinates have
not been registered to those metric scenes. Earlier Atlas-depth proxy exports
remain available as diagnostics and are not the preferred physics reference.

Measured RGB/depth timestamps are associated within 20 ms and mocap poses
interpolated across brackets no longer than 50 ms. Held-out frames enter neither
geometry fusion nor texturing. Depth evaluation uses measured cameras without
pose fitting; inferred floor and collision boxes are excluded.

| Capture | Held-out views | Mean depth coverage | Median error | 90th-percentile error |
| --- | ---: | ---: | ---: | ---: |
| Freiburg 1 room | 24 | 95.1% | 1.84 cm | 10.19 cm |
| Freiburg 2 desk | 18 | 96.5% | 2.45 cm | 36.01 cm |
| Freiburg 3 office | 23 | 98.2% | 2.19 cm | 10.60 cm |

Errors describe matched visible pixels; missing surfaces are reported through
coverage. The desk scene's large error tail precludes a claim of uniformly
centimeter-accurate geometry. Unseen geometry, floor extent, masses and friction
remain incomplete or authored.

All three metric exports passed assigned MuJoCo support/drop/push tests, asset
dependency audits and native PhysX CPU cube checks. PhysX checks do not validate
humanoid control. A dense scene initially exceeded MuJoCo collision workspace;
the export now allocates 256 MB, retaining its colliders, and the rerun passed.

Stand/reach/height tests at three initial starts per capture scored 2/9, 9/9 and
9/9. All nine first-room starts were initially valid at the 8 mm penetration
threshold; later furniture contacts caused failures. A separate first-room set
screened for the full workcell scored 9/9. Both sets are retained.

The primary manipulation comparison uses the same six relative configurations
per scene, baseline ported to the robot start frame versus the frozen selected
skill, with a common 35 s deadline and screened workcell.

| Capture | Baseline | Selected frozen skill |
| --- | ---: | ---: |
| Freiburg 1 room | 1/6 | 2/6 |
| Freiburg 2 desk | 1/6 | 2/6 |
| Freiburg 3 office | 1/6 | 2/6 |

All 36 episodes executed with no preflight blocks or execution errors. The same
six relative layouts repeat in each background; the 18 selected-skill episodes
are not 18 independent layout samples. Identical success counts provide limited
background-transfer evidence, not broad scene generalization. Earlier partial
22 s diagnostics are preserved but superseded by this completed comparison.

Two local onboard review videos encode already recorded RGB frames:
[one successful episode](../outputs/robustness_20261125/review_videos/success_onboard.mp4)
and [one failed episode](../outputs/robustness_20261125/review_videos/failure_onboard.mp4).
They were chosen after outcomes for inspection, introduce no new trials and
should not be interpreted as a representative success-rate estimate.

## Reproduction and limitations

Use the project's existing `.venv-skill-lab` and pinned ScaleBFM checkpoint.
Audit replay and scene suites resume exact saved jobs. Live exploration scripts
require a new output directory and make model calls; do not rerun them blindly.

```bash
.venv-skill-lab/bin/python scripts/run_randomized_curriculum.py \
  --mode audit --output outputs/robustness_20261125/representation_audit_frozen
.venv-skill-lab/bin/python scripts/evaluate_scene_skill_packages.py \
  --study-root outputs/robustness_20261125 \
  --selected-package skill_library/push_active_perception_20261126 \
  --output outputs/robustness_20261125/scene_skill_tests_protocol
.venv-skill-lab/bin/python scripts/run_randomized_curriculum.py \
  --mode curriculum --split test --seed 38100 --count 24 --horizon 1 \
  --seconds 35 --independent-shapes --independent-distractors \
  --representations as_saved \
  --skill skill_library/push_active_perception_20261126/skill.json \
  --output outputs/robustness_20261125/independent_factors_frozen
.venv-skill-lab/bin/python scripts/report_skill_coverage.py \
  --root outputs/robustness_20261125 --output reports/skill_coverage_20261126.json
```

Study scripts and saved `experiment.json`/`suite.json` files preserve seeds,
budgets, programs, configurations and evaluation rules. `source_snapshot_01`,
`_02` and `_03` preserve code locally with hashes. Some early long-lived workers
cached modules while source files evolved; their on-disk per-episode hashes alone
are insufficient to reconstruct the loaded code. Their provenance notes disclose
this. Prefer the fresh-process final validation, frozen audit repeat and explicit
snapshots. New workers freeze source hashes at their first manifest.
`source_snapshot_transfer/` additionally preserves every core source hash at the
transfer worker's startup; reconstructed historical file bytes were hash-checked.

The skill-lab suite passed 68 tests (14 upstream Torch deprecation warnings).
Python compilation and `git diff --check` also passed. Physics results above
come from executed rollouts and native engine checks, separately from unit tests.

These experiments use a frozen G1 controller with fixed rubber hands, known
upright colored objects/markers and ideal simulated camera extrinsics/localization.
They do not validate grasping, open-world perception, household long-horizon
planning or real-robot transfer. The simulator CLI replays the stage payload;
the protocol's `run(ctx, inputs, package=...)` adapter requires an embedding host
for checks, stepping, stop and independent assessment. Declared effects and
candidate symbolic rules remain unverified unless supported by recorded tests.

The results motivate start-aware reachability checks, collision checking over
the motion, contact feedback and reacquisition between subtasks. Increasing the
number of waypoints alone has not produced a reliable longer skill.
