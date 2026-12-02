# Captured-office tabletop pick evaluation

The target and distractor start as movable textured meshes on the existing
office desk. RGB uses the registered Atlas splats and composited dynamic
geometry. Metric depth comes from mesh rendering. Both channels use the
`head_rgbd` camera. The policy localizes the requested object with Qwen3-VL
and refines its box using natural color and tabletop-relative depth.
ScaleBFM uses robot proprioception. Exact object poses, opposed contact, lift
height, and unintended contact force are evaluator measurements.

The desk is calibrated to 0.74 m. A derived scene adjusts three reconstructed
collision boxes near the east edge that extended above the desk. Each run
verifies settled support contact, placement tolerance, and initial robot
clearance before starting the controller.

The generated objects are procedural models of an apple and banana. Their
textures, metric dimensions, collision geometry, mass and friction are
specified in the catalog. They have no physical-object scan provenance.

## Reproduction

Use the Gaussian-capable MuJoCo Core 4.0.1, MuJoCo Warp 4.0.1, and Warp
1.19.0 runtime, the repository's ScaleBFM checkpoint, and local Qwen3-VL-2B
snapshot revision `89644892e4d85e24eaac8bacfd4f463576704203`. From the
repository root, set `VISION_SNAPSHOT` to that local snapshot and run:

```bash
python scripts/evaluate_tabletop_pick.py --vision-snapshot "$VISION_SNAPSHOT" \
  --seeds 201 202 203 --output outputs/tabletop/reproduction
```

The runner saves a summary and the raw evidence for each case. For a single
command, use `agentic-humanoid instruct` as described in the README. Seed
15 is the follow-up task, “pick the banana from the desk” with the apple as
distractor. The banana must lift more than 7.5 cm, remain held with opposed
contact through the last 0.75 seconds, and leave the apple undisturbed.

## Development and held-out results

The first frozen sweep on seeds 101–103 passed 0/3 for each object. The apple
lost opposed contact before reaching the lift gate. The banana failed to
establish a sustained grasp. Both hidden-target controls abstained and both
open-hand controls failed the grasp gate.

Development seeds 1 and 2 passed after reducing the apple wrist setback to
90 mm and bounding the banana wrist rotation correction to ±0.10 rad. The
revised configuration was then tested on seeds 201–203.

| Object | 201 | 202 | 203 |
| --- | --- | --- | --- |
| Apple | Pass | Pass | Pass |
| Banana | Lift gate failed | Pass | Pass |

The independent banana follow-up passed on seed 15, lifting 12.9 cm and
holding through the terminal window with the apple undisturbed. The first and
last paired camera recordings show 9.9 cm of head-camera translation and
changes in both RGB and depth.

The revised benchmark met its acceptance criteria. Neither object triggered a
fall or wrong-object pick in the six held-out trials and four controls. Both
hidden-target controls abstained, and both open-hand controls failed at the
grasp gate. The complete simulator test suite passed 85 tests.

Local evidence is under `outputs/tabletop/frozen_v2_apple`,
`outputs/tabletop/frozen_v2_banana`, and `outputs/tabletop/followup_v2`.
