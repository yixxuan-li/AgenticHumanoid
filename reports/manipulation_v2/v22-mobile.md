# Mobile skills V2.2

**Pelvis-only walking passed in all three open scenes.** Combined-mode walking
and ground manipulation remain experimental. This is one run per condition,
with Coastal used for development and Urban and Japanese Modern used for
transfer. The same controller, prompts and parameters ran in every scene.

## Matched walking trials

The command requested 30 cm forward. The independent evaluator required at
least 25 cm forward, less than 15 cm lateral displacement and no fall.
Distances below are in centimetres. Both versions used the same criteria.

| Scene | Mode | V2.1 forward | V2.2 forward | V2.2 lateral | Outcome |
|---|---:|---:|---:|---:|---|
| Coastal | 0 | −0.3 | 30.7 | −3.1 | Pass |
| Urban | 0 | 10.4 | 32.7 | −3.6 | Pass |
| Japanese Modern | 0 | 5.9 | 30.8 | −2.4 | Pass |
| Coastal | 2 | 4.2 | 4.9 | −0.4 | Lost clearance |
| Urban | 2 | 4.0 | 4.5 | −0.2 | Lost clearance |
| Japanese Modern | 2 | 4.6 | 4.8 | −0.4 | Lost clearance |
| Office | 0 | 0.0 | 0.0 | 0.0 | Blocked before motion |
| Office | 2 | 0.0 | 0.0 | 0.0 | Blocked before motion |

Mode 0 controls the pelvis. Mode 2 also tracks the wrists. During walking,
V2.2 refreshes floor attitude, angular velocity and swept clearance every
20 ms, up from every 80 ms. It ramps the horizontal pelvis command over
250 ms. No clearance threshold changed. A Coastal development run exposed
a gap in visible floor coverage as the camera tilted. Mode 2 still stopped
within 320 ms in the open scenes. Both Office controls correctly returned
`no_feasible_corridor` before motion and count as unsuccessful walks.

## Matched manipulation trials

Mode 2 attempted ground pickup with an orange, bimanual carry with a banana
and handoff with a carton. **Both versions scored 0/9.** V2.1 recorded nine
falls. V2.2 stopped all nine attempts during approach before hand contact.
The simulator ended at each stop, so zero recorded falls cannot establish
that the robot could remain upright or recover.

| Scene | Ground pickup | Bimanual carry | Handoff |
|---|---|---|---|
| Coastal | Balance limit | Balance limit | Balance limit |
| Urban | Floor unavailable | Floor unavailable | Balance limit |
| Japanese Modern | Balance limit | Balance limit | Balance limit |

The first Coastal revision refreshed floor feedback and bounded the pelvis
correction. Pickup and handoff lost sight of the object and bimanual carry
still fell. The final revision also limits the wrist goal relative to encoder
kinematics and stops on excessive tilt. The right wrist reference reached
the 12 cm lead limit in all nine attempts. The remaining problem is tracking
the low reach while keeping the feet supported and the target visible.
No lift, transport or release was demonstrated. Mode 1 was outside this
comparison. Mode 0 cannot manipulate and its nine unsupported rows are
excluded.

## Reproduction and evidence

Use the [hybrid runtime](../../docs/MANIPULATION_V2.md) with the ScaleBFM
medium checkpoint, MuJoCo, Warp mesh depth, Gaussian RGB and GPT-6.3 Astra.
The [V2.2 manifests and cases](v22-mobile.json) include the commands, model,
input digests and results. The [V2.1 cases](v21-mobile.json) were matched
by scene, task, mode, object, instruction, relation and fixture flags.
There were 17 completed V2.2 trials and no provider or runtime errors.
The 3/17 physical passes all came from mode 0 walking, up from 0/17.

Local traces, stage logs and synchronized videos are under
`outputs/gait-dev/{frozen,blocked}/`. Development runs are separate.
The audit checked the first and last video frames, recorded control modes
and frozen Python source hashes. External views and physics metrics were
used only for evaluation.
