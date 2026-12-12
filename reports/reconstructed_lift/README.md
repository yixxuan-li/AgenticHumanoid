# Reconstructed manipulation trials

**The frozen Dex3 joint controller passed 20/20 Office lifts and 57/60
cross-scene lifts (95%).** The robot used a fixed pelvis and stationary
targets. Each scene used the same five simulated objects and four relative
positions. The transfer worktables were 5 cm lower than the Office desk.

| Panel | Visible passes | Correct stops before motion | Evidence |
|---|---:|---:|---|
| Office lift | 20/20 | 5/5 | [Results](joint-office-summary.json) and [freeze](joint-office-freeze.json) |
| Coastal lift | 19/20 | 5/5 | [Transfer results](joint-transfer-summary.json) |
| Urban lift | 19/20 | 5/5 | [Transfer results](joint-transfer-summary.json) |
| Japanese Modern lift | 19/20 | 5/5 | [Transfer freeze](joint-transfer-freeze.json) |
| Three-scene cart push | 11/12 | 6/6 | [Results](cart-summary.json) and [freeze](cart-freeze.json) |
| Three-scene handoff | 52/60 | 15/15 | [Results](handoff-summary.json) and [freeze](handoff-freeze.json) |

Every lift required continuous hand contact and at least 5 cm elevation
through the final second. All three transfer failures involved the banana
at (−31, −36) mm. The four other objects passed every visible case.
These counts describe the tested fixtures. Repeated objects and placements
across rooms limit what they establish about unseen objects or layouts.

The [first joint run](joint-first.json) passed 13/20. The index finger
struck some targets before descent. A higher elbow approach passed all
20 cases on diagnostic replay, then passed on fresh positions. The worker
pool stalled before the last control on the first attempt at that fresh
panel. The results above come from a full rerun after removing the worker
recycling limit. The joint controller uses calibrated gravity compensation
and an encoder servo. Its simulator weld anchors at the pelvis. The earlier
ScaleBFM tests used a default world anchor that permitted several centimeters
of drift, so differences between those controllers include a fixture change.

The [first cart panel](cart-first.json) passed 4/12. A distant red patch
could be chosen as the handle, and farther targets exceeded the reach.
The next revision used a near-depth handle mask and tilted the wrist.
It passed 3/4 in Coastal, 4/4 in Urban and 4/4 in Japanese Modern. One
Coastal placement lacked sufficient depth coverage for the requested push.
Every hidden handle and blocked path caused a stop before movement.
This task is a short stationary push with physical wheels and a free cart.
The robot does not walk behind it.

The receiving hand initially arrived late and fell short of the object.
Coordinating both arms against a shared trunk pose and starting the left
arm during lift improved the nominal development cases from 0/5 to 5/5.
The frozen handoff panel then passed 16/20 in Coastal and 18/20 each in
Urban and Japanese Modern. Four can, three banana and one carton trials
failed. The receiver needed continuous contact without donor hand contact
at least 5 cm above the starting height for the final second.

See the [curriculum and reproduction commands](../../docs/RECONSTRUCTED_LIFT_CURRICULUM.md).

## Earlier ScaleBFM trials

The [iteration plan](../../docs/RECONSTRUCTED_LIFT_CURRICULUM.md) separates
development trials from the Office and cross-scene gates. These are
controller-only tests with explicit task intent, fixed pelvis, ScaleBFM
mode 1, Dex3, Gaussian RGB and aligned mesh depth. The evaluator counted
only lifts with continuous hand contact at least 5 cm above the starting
height for the final second.

## Development

Each revision used the same five objects at the original placement and
at a displacement of 25 mm forward and 30 mm left. Each also ran five
hidden-object controls. A refusal on a visible case counts as a failure.

| Revision | Original | Shifted | Hidden stops | First problem observed |
|---|---:|---:|---:|---|
| Baseline | 1/5 | 0/5 | 5/5 | The red detector missed the four other colors |
| Color and surrounding plane | 0/5 | 0/5 | 5/5 | Near the target the hand obscured the surrounding surface |
| Component curvature | 2/5 | 0/5 | 5/5 | A sphere could not reliably fit the other shapes |
| Measured table and upper surface | 4/5 | 0/5 | 5/5 | All five shifted grasps lost contact |
| Wrist feedback and shorter lift | 4/5 | 1/5 | 5/5 | The can transferred to the shifted position but the fruit slipped |
| Lower pinch reference | 3/5 | 3/5 | 5/5 | Shifted carton and orange improved, but the nominal can lost its surface estimate |
| Adaptive wrist feedback | 4/5 | 4/5 | 5/5 | Neither banana grasp held |

The calibrated table estimate rejects markings near support height.
When a round fit fails, the controller checks the height and span of a
visible upper section and centers a pinch using that section and the
current support. Both calculations use the current onboard frame.

For the shifted fruit, the wrist tracked the command within about 2 cm,
but the thumb contacted the top of the fruit and slipped. A bounded
Jacobian-transpose correction moved the shifted apple and orange over
13 cm up. Neither stayed elevated for the final second. Increasing
stiffness or starting thumb closure earlier also failed the retention
criterion on these two objects. The banana had no sustained opposed grip.

A stronger correction passed the shifted apple, orange, can and carton in
subset diagnostics, but lost the nominal can and carton. The adaptive
revision measures the wrist position relative to the current command
300 ms into reach. It reduces the correction as forward lead increases
from 7 to 15 mm. Only the scalar feedback gain carries into closure.
The same rule applies to every object and position. A preliminary
constant-correction qualification job was cancelled before any trial
result was used. The adaptive candidate was frozen before evaluating
its reserved positions.

## Office qualification

The first [frozen Office panel](office.json) passed **8/20** visible cases
and all five controls. The nearer positions accounted for ten failures.
Nine reaches missed the settling criterion and one could not verify the
target surface. At the farther positions the banana failed twice. This
score rules out transfer at the 90% gate.

A follow-up diagnostic changed the wrist correction to oppose excess
forward lead. On the same four positions it recovered both nearer apple
cases and lost one farther apple case. These four reruns are development
evidence only. The bidirectional revision uses the encoder tracking error
to choose between assisting and limiting reach. Its second qualification
panel uses new positions, so the difference between the two qualification
rates alone cannot establish a causal gain.

### Fresh positions with bidirectional feedback

| Object | −25, −40 | −30, +30 | +30, −30 | +20, +40 | Passes |
|---|---|---|---|---|---:|
| Apple | Pass | Pass | Pass | Pass | 4/4 |
| Orange | Grip lost | Pass | Pass | Pass | 3/4 |
| Can | Surface unverified | Pass | Pass | Pass | 3/4 |
| Carton | Pass | Grip lost | Grip lost | Pass | 2/4 |
| Banana | Grip lost | Grip lost | Grip lost | Grip lost | 0/4 |

The columns give forward and left displacement in millimetres.
The [second Office panel](confirmation.json) had no runtime errors.
An independent check of each pass found hand contact and at least 50 mm
of object elevation on every one of the final 200 physics samples. Both
qualification panels used the same physical thresholds and a 5 ms step.
Each cell represents one trial. The bidirectional rate is 5/10 for nearer
placements and 7/10 for farther ones.

Grip loss accounts for seven of eight failures. Even perfect results
on all other objects would yield only 16/20 if every banana still fails.
