# Saved onboard experiment skill

Status: **validation_selected**. Observation mode: **onboard_vision**.

`skill.json` and `knowledge.json` are the registry-selected pair. Candidate programs and their decisions are retained under `candidates/`. Saving a file does not establish acquired capability or validated symbolic rules. See `manifest.json` and `evidence.json` for selection and physical execution evidence.

Replay in the same bounded simulation benchmark:

```bash
.venv-skill-lab/bin/humanoid-lab run --skill skill_library/push_camera_20261124/skill.json --config skill_library/push_camera_20261124/replay_development.json --observation-mode onboard_vision --output outputs/skill_lab/new_replay
```

## Robot Skill Protocol v1

This package now includes [skill.contract.json](skill.contract.json). See the [protocol](../../docs/ROBOT_SKILL_PROTOCOL.md) for inputs, execution, and validation semantics. The implementation and historical evidence are unchanged; this migration does not establish improved task performance. The package adapter requires a host context; the replay command above uses the legacy benchmark runner.

## Representation coverage

The original world-axis program succeeded in 1/12 targeted diagnostic cases: 1/4 whole-workcell transforms and 0/8 independent start/goal variations. See [coverage.json](coverage.json). This does not establish general start-position robustness. The historical frozen test evidence remains separate.
