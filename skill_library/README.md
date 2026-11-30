# Robot skill library

These packages implement the [Robot Skill Protocol](../docs/ROBOT_SKILL_PROTOCOL.md).
They are robot behaviors, distinct from coding-agent `SKILL.md` workflows.

| Package | Meaning and measured status |
| --- | --- |
| [push_camera_20261124](push_camera_20261124/) | Historical world-axis push. Original frozen test 1/2; later diagnostic coverage 1/12, including 0/8 independent-start/goal cases. |
| [control_baselines_20261126](control_baselines_20261126/) | Authored standing, reaching and body-height baselines; each passed 8/8 independent-start control probes. They are not agent-learned manipulation skills. |
| [push_active_perception_20261126](push_active_perception_20261126/) | Agent-refined push with guarded observation and bounded body scanning. Fresh-process paired validation 0/6 → 2/6; selected frozen test 3/12. Limited robustness; not verified for general manipulation. |
| [experimental_ordered_push_20261126](experimental_ordered_push_20261126/) | Experimental transferred multi-goal programs, with unsuccessful proposals preserved. Two- and three-goal frozen tests each 0/6; no reliable composed capability established. |

Read each `skill.contract.json`, `coverage.json` where present, and evidence files
before reuse. Inputs, frames, sensing assumptions, deadlines and validation scope
are part of the interface. Initial visibility can be acquired by an explicitly
guarded active-perception program; unknown poses must not permit a blind reach.

The current simulator CLI can replay `skill.json`. The protocol's `run(ctx,
inputs, package=...)` adapter additionally requires a host implementing the checks,
physics stepping, stopping and independent task assessment described in the
protocol. Declared effects and candidate symbolic rules are not validated effects.
