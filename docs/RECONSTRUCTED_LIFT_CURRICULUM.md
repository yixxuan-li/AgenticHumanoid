# Reconstructed lift iteration

The first goal is a stationary Dex3 lift from a reconstructed tabletop with
a fixed pelvis. The operator specifies a colored object and a lift-and-hold
task. The local detector and joint controller run without an API.
This measures manipulation with explicit intent. It does not measure language
planning, free-standing balance, placement or mobile transfer.

## Promotion rules

| Stage | Visible trials | Hidden controls | Decision |
|---|---:|---:|---|
| Office development | 10 | 5 | Compare revisions on identical inputs |
| Office qualification | 20 | 5 | At least 18/20 (90%) opens transfer |
| Frozen transfer | 60 | 15 | At least 51/60 (85% pooled) opens new tasks |
| Expanded tasks | Separate panels | Task-specific | Cart pushing and bimanual object transfer |

Each physical pass requires at least 50 mm of lift and continuous hand contact
throughout the final second. A transient lift or a visual judgment cannot pass.
Each negative control must stop before motion because the target or support
is unobserved. No negative control contributes a positive task success. A
missed detection on a visible case is a failure. Runtime errors block the
gate until retried. A failed control blocks promotion even at 100% visible
success.

Each panel crosses apple, orange, blue can, green carton and banana with
the same fixture displacements. Development uses (0, 0) and (+25, +30) mm.
The current qualification panel uses (−31, −36), (−26, +37), (+27, −34)
and (+31, +33) mm. Retired panels remain in the evaluation reports.
The first joint controller used (−32, −30), (−23, +32), (+22, −32)
and (+32, +25) mm. Those trials informed the raised elbow approach.
Coordinates are forward and left relative to the nominal tabletop fixture.
Only the simulator moves the props. The controller receives the requested
color and shape description, current head RGB-D, calibration, timing and encoders. No scene name,
fixture displacement, simulator contact signal or object pose is a policy
input. The [skill protocol](ROBOT_SKILL_PROTOCOL.md) applies to every revision.

Repeat the qualification matrix in Coastal, Urban and Japanese Modern with
the same executable and parameters. Examine each scene and object separately
alongside the pooled gate. A panel rate describes those cases only. If a
qualification failure informs tuning, treat that panel as development evidence
and specify fresh held-out positions before claiming independent validation.

## Running a revision

Use the [hybrid runtime](RECONSTRUCTED_MANIPULATION_PLAN.md) with the local
registered assets, ScaleBFM medium checkpoint and CUDA. From the repository
root, set the dependency path to your hybrid installation.

```bash
export PYTHONPATH=/tmp/ah-hybrid-deps
.venv-skill-lab/bin/python scripts/iterate_reconstructed_lift.py \
  --variant joint --workers 4 \
  --output outputs/lift-qualification
```

Use `--development` for the smaller development panel. Each joint trial saves
the initial head image, simulator fixture and physical result including peak
pelvis drift. The older ScaleBFM variants also write wrist and closure traces.
Use `--compare baseline geometry adaptive bidirectional --development` for
a matched comparison of those variants. Without `--development` the runner
also qualifies the best eligible candidate. Ties favor the earlier argument.
Do not attribute differences across mount revisions to control alone.

There is no direct transfer switch. A passing Office run starts transfer
automatically. Expanded tasks require separate physical evaluators and are
only marked eligible after the transfer gate.

Each panel writes `freeze.json` and `summary.json`. The runner checks the
source and checkpoint identity across promotion, hashes scene assets
separately and refuses to resume a changed panel. Rerun an interrupted
command unchanged. Incomplete trials are archived before retry. Use a new
output directory for a new revision.

## Revisions and scope

The default `joint` revision uses one initial head RGB-D observation to
generate joint references for a stationary target. It estimates the local
support and selects a grasp profile for round, cylindrical, rectangular or
elongated objects from task intent. The wrist descends from above, the digits
close in sequence and the wrist rises about 11 cm. An encoder servo runs at
200 Hz using the calibrated robot inertia and bias forces. No object estimate
is updated during this motion. Moving targets and general visual recovery
are outside this test. The simulator anchors its weld at the pelvis because
the previous default world anchor allowed substantial position-dependent
drift. This is a change to the fixture as well as a new controller.

The earlier `bidirectional` revision applies a bounded wrist correction based on
encoder forward kinematics. The correction ramps in during the reach and
fades out at lift. A positive wrist lead means that the hand has moved
farther forward than commanded. At 300 ms the controller selects a gain
from current tracking error. Below 15 mm lead it assists forward reach,
with full gain at 7 mm or less. Above 18 mm it applies the shorter wrist
reference, with full gain at 22 mm. In between, no extra force is applied.
These parameters stay fixed across scenes and objects. The requested
color selects a hue band, and local support and object geometry come from
the current depth frame. The current task vocabulary expects one raised
target matching the requested color. Ambiguity causes a stop.

A lower peak lift, a measured touch or a gain on development objects
cannot open a gate. See the [matched trials](../reports/reconstructed_lift/README.md)
for retained and rejected changes.

## Expanded task gates

The expanded runner checks both lift summaries against the frozen source
identity, scene assets, trials and thresholds. Start it after the lift run.

```bash
for task in cart handoff
do
  .venv-skill-lab/bin/python scripts/iterate_reconstructed_transfer.py \
    --lift outputs/lift-qualification --task "$task" --output "outputs/$task-qualification"
done
```

Each task uses one frozen skill in Coastal, Urban and Japanese Modern.
The initial development panel uses the nominal position in Coastal. For
development only, add `--development` and choose a separate output folder.
The current qualification offsets in millimeters are (−33, −34), (−27, +35),
(+25, −37) and (+33, +31). The previous panel at commit `22cef8a` used
(−29, −35), (−24, +31), (+23, −34) and (+31, +32). Its failures informed
the new receiving postures and depth sampling. All controls must stop before motion.
The visible threshold is 85% pooled within each task.

* Cart push requires 11 of 12 passes. The simulated hand must touch the
  handle and the cart must advance at least 80 mm. Final lateral drift
  must stay below 40 mm, vertical drift below 30 mm and the cart up axis
  must have a vertical component above 0.98. Each scene includes a hidden
  handle and a blocked route. The depth check samples two height bands
  across the width of the short push. It does not certify a walking route.
* Handoff requires 51 of 60 passes. The donor hand must touch the object
  at least 50 mm above its initial height for at least 40 physics samples
  in total. The receiver must then maintain that elevation and continuous
  contact without donor hand contact for the final second. Each scene
  includes five hidden-object controls. Simultaneous contact is reported
  separately. The receiving arm starts moving while the donor lifts and
  both arms use the same trunk pose at transfer.

These tests use simulation, a fixed base, one initial calibrated head frame,
explicit object descriptions and joint encoder feedback. They measure
stationary manipulation with known object categories. They leave free-standing
balance, navigation, moving objects, unseen shape categories and hardware
transfer untested.


## Checking the recorded trials

Run `python scripts/verify_reconstructed_panels.py` with Python 3.11 or
later to compare the saved qualification rows to the schedules, source
hashes, physical metrics and promotion thresholds. Add `--assets` in the
hybrid runtime to check the local checkpoint, robot and scene files too.
The verifier reads the saved evidence. Reproducing the physics requires
the original local simulator dependencies and registered scene bundles.
The joint controller uses the robot and initial joint metadata from the
ScaleBFM installation. The freeze includes the medium checkpoint shared
by the evaluation harness even though joint mode does not run the network.
