---
name: simulated-skill-exploration
description: Propose grounded humanoid manipulation tasks, define measurable evaluation criteria, and compare skill revisions in the AgenticHumanoid captured-office RGB-D tabletop benchmark.
---

# Simulated skill exploration

Read the tabletop benchmark section of the repository README for the runtime and commands. Use the tabletop asset catalog and supported instruction grammar to propose an executable task. State the instruction, target and distractor, registered support, seed split, expected physical effect, and negative control before running it. For a new object, supply metric textured geometry, collision meshes, mass, friction, and asset provenance. Confirm that it settles on the named support and is visible from the head camera.

Keep head Gaussian RGB and mesh depth as the policy's scene observations. ScaleBFM uses robot proprioception. Use telemetry such as exact object pose and opposed-finger contact to score effects independently. Report the first failed gate and save paired RGB and depth for diagnosis.

Start with the frozen baseline. Use fresh development seeds to try a bounded change to detection or grasp parameters. Run baseline and candidate on the same layouts, including cases that swap the target and distractor. Compare successful picks and stage progress. A pick requires more than 7.5 cm of lift with opposed contact and a terminal 0.75 s hold. Require no falls, no wrong-object picks, and no false success in hidden-target and open-hand controls.

Freeze the candidate before testing on three untouched seeds per object. Require at least two passes per object and apply the same safety and control criteria. Use `scripts/evaluate_tabletop_pick.py` for the default runner. Record all attempted seeds, source and asset identities, settings, and the first failed gate. A failed held-out case stays in the evaluation record. After three development rounds, report any remaining gap with a reproduction command and label the revision unvalidated.
