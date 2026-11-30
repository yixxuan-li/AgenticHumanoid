# Saved onboard experiment skill

Status: **validation_selected**. Observation mode: **onboard_vision**.

`skill.contract.json` describes the Robot Skill Protocol v1 package. See `docs/ROBOT_SKILL_PROTOCOL.md` in the source repository for the host interface.

`skill.json` and `knowledge.json` are the registry-selected pair. Candidate programs and their decisions are retained under `candidates/`. Saving a file does not establish acquired capability or validated symbolic rules. See `manifest.json` and `evidence.json` for selection and physical execution evidence.

Replay in the same bounded simulation benchmark:

```bash
.venv-skill-lab/bin/humanoid-lab run --skill skill_library/push_active_perception_20261126/skill.json --config skill_library/push_active_perception_20261126/replay_development.json --observation-mode onboard_vision --output outputs/skill_lab/new_replay
```

## Current-stack validation and coverage

Fresh-process paired validation improved from 0/6 to 2/6 successes. The selected frozen program succeeded in 3/12 held-out cases. See `current_stack_validation.json` and `coverage.json`. This is a validation-selected skill with limited robustness, not a verified general manipulation capability. Initial visibility is optional because the program gates hand motion on fresh poses and can scan with bounded body turns.

Postselection tests are saved separately in `postselection_evidence.json`: 3/12
on a further cohort with independently varied geometry and distractor counts,
and 2/6 in each of three measured indoor backgrounds (baseline 1/6 each).
The six relative scene layouts repeat across backgrounds. All tests use the
same frozen program; none was used to tune or select another revision.
