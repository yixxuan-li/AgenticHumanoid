# Skill representation and exploration study — 2026-11-26

The requested study tracks whether a representation remains useful when robot
starts, objects, goals and scenes change. Raw evidence is under
`outputs/robustness_20261125/`; maintained aggregate evidence is generated in
`reports/skill_coverage_20261126.json`. Intermediate reports are explicitly marked
running and must not be presented as completed evaluations.

## Implemented study

- Paired world-axis, robot-start-frame, observed goal-frame and goal-frame with
  explicit bounded camera-pose memory representations.
- Separate whole-workcell rigid transforms and independent robot-start/goal tests.
- Seeded development, validation and test curricula with independent robot start
  offsets up to 12 cm and heading offsets up to 0.5 rad, in addition to global
  translations and rotations. Known boxes/cylinders vary in size, yaw, mass and
  friction; up to three distractors are sampled without initial overlap.
- Continuous-state tasks with one, two or three ordered push goals. Each
  intermediate full-footprint goal must persist 0.2 s. The final region and hand
  clearance must persist 1 s. No resets between subtasks.
- Live GPT proposals use development observations and aggregate validation
  decisions only. Selected single-goal programs are composed into longer initial
  programs without using their held-out results. Test snapshots are immutable.
- The selected package exporter now includes protocol contracts with the actual
  waypoint bindings, deadline and sensing assumptions.

Commands:

```bash
.venv-skill-lab/bin/python scripts/run_randomized_curriculum.py \
  --mode audit --output outputs/robustness_20261125/representation_audit
.venv-skill-lab/bin/python scripts/explore_randomized_tasks.py \
  --output outputs/robustness_20261125/agent_exploration --bashrc
.venv-skill-lab/bin/python scripts/report_skill_coverage.py \
  --root outputs/robustness_20261125 --output reports/skill_coverage_20261126.json
```

Audit suites can resume completed jobs with exact saved configuration identities.
Interrupted live exploration is intentionally not replayed automatically: inspect
its request/usage records and preserve any existing evidence first.

## Public indoor captures

Downloaded the RGB movies and published trajectories for `freiburg1_room`,
`freiburg2_desk` and `freiburg3_long_office_household` from the
[official TUM RGB-D download page](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download).
Twelve sharp time-ordered frames were reviewed for each capture. Low-depth or
low-confidence views were excluded before Atlas reconstruction. No generated
completion views were added: missing coverage remains an explicit limitation.
These are three source captures, not evidence of three independent households.

Attribution: J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers,
*A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012. The dataset
is [CC BY 4.0](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license).
Downloaded-file SHA-256, source URLs, frame selections, exclusions and operation
IDs are retained locally. Private API responses and signed download URLs are
excluded from maintained reports and source control.

For the earlier Atlas-depth proxies, scale is provisional. Similarity fitting to the metric camera trajectory uses
approximate AVI synchronization, not original RGB timestamps. Fits exceeding
0.20 m RMS are rejected; the native-unit assumption is then disclosed. The
`freiburg1_room` fit was rejected (0.554 m RMS); `freiburg2_desk` and
`freiburg3_long_office_household` fit residuals were 0.088 m and 0.028 m.
Neither result certifies scene metric accuracy. Near-horizontal lower-tail
RANSAC floor estimates require rendering and physics review after export.

## Interpretation limits

Representation covariance is distinct from reliable task completion. A frame
change can preserve intended geometry while perception, reachability, contact and
tracking still fail. Stored pose estimates do not imply current visibility.
Known geometry and color markers are explicit priors; this is not open-world
object recognition. The frozen G1 controller has fixed rubber hands and no finger
actuator interface. Ordered tabletop pushes test bounded composition, not general
household long-horizon manipulation. Authored movable props in reconstructed
backgrounds remain distinguishable from the source scene's static furniture.

## Follow-up work and service limits

The completed 48-case diagnostic scored world axes 1/12, robot-start frame 4/12,
live goal frame 1/12 and goal frame with pose memory 2/12. Robot-start-frame
successes were confined to the four whole-workcell transforms; all eight
independent-start/goal cases failed. The original package now carries this
exact-program evidence in `coverage.json`, separate from its historical test.

Standing, reaching and body-height control each passed 8/8 independent-start
control cases. Three evaluated baseline packages are saved under
`skill_library/control_baselines_20261126/`. They are authored control baselines,
not newly learned manipulation capabilities.

Atlas `splats2Mesh` submission returned HTTP 402 after the splat jobs were
submitted. No repeated mesh submissions were attempted. Native SPZ outputs are
preserved. A local Open3D TSDF/voxel-box fallback exported three rough proxy
scenes from the already downloaded posed RGB-D. The first proxy passed assigned
MuJoCo cube tests but has large visual holes and no observed clear area for an
added table. These limitations are retained, not edited away.

The original TUM RGB-D archives were downloaded to reconstruct a
separate metric-sensor reference. Their original RGB/depth timestamps and mocap
poses avoid the AVI synchronization approximation. Metric depth does not recover
unseen furniture or physical parameters. The measured-data coordinate system is
kept separate from the Atlas SPZ coordinate system unless registration is tested.

All three metric references and MuJoCo/USD exports are now complete. Their
held-out depth checks and native engine validation are reported separately from
the earlier Atlas-depth proxies in [the results](ROBUSTNESS_RESULTS_20261126.md).

A 0.30 rad body-turn probe produced 0.285 rad measured heading change with
0.018 rad final orientation error and no forbidden contact. The stage interface
now permits bounded upright root yaw and a fresh-pose availability condition.
A separate active-perception study scans before hand motion and exits without a
blind reach when poses remain absent. Its development/validation/test seeds are
15100/16100/17100; prior frozen tests are excluded from proposal feedback.

## Completed selection and background tests

The active-perception candidate passed fresh-process paired validation 2/6 versus
0/6 and frozen tests 3/12. It is saved in
`skill_library/push_active_perception_20261126/`; it remains only partially robust.
The original exploration's interrupted automatic test is explicitly superseded
by `active_perception/final_stack/` rather than silently merged with it.

The common-35-second scene comparison completed all 36 episodes: baseline 1/6
and selected skill 2/6 in each capture. The same six relative layouts repeat
across backgrounds. The metric scenes passed assigned MuJoCo and native PhysX
CPU cube checks; their held-out depth tails and motion-clearance failures remain
visible in the results. The latest skill-lab test run passed 68 tests, with 14
upstream Torch deprecation warnings.

The two-goal transferred skill completed two model calls and 24 exploration
episodes, promoted no candidate and passed 0/6 frozen tests. The three-goal
follow-up also completed 24 exploration episodes, promoted no candidate and
passed 0/6 frozen tests. Both packages are saved under
`skill_library/experimental_ordered_push_20261126/` as unvalidated baselines.
The independent-factor frozen cohort completed 3/12 without new model calls.

Final aggregate: 453 recorded physics episodes, including replays, partial
diagnostics and development/validation; 14 stage-program model calls and 724,922
reported tokens. These totals do not imply independent test samples. All required
study checks in the JSON report are complete. Full results, reproduction commands,
source snapshots, scene quality limits and protocol-host limitations are in
[the results](ROBUSTNESS_RESULTS_20261126.md).
