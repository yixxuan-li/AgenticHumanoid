# Saved onboard experiment skill

Status: **unvalidated_baseline**. Observation mode: **onboard_vision**.

`skill.contract.json` describes the Robot Skill Protocol v1 package. See `docs/ROBOT_SKILL_PROTOCOL.md` in the source repository for the host interface.

`skill.json` and `knowledge.json` are the registry-selected pair. Candidate programs and their decisions are retained under `candidates/`. Saving a file does not establish acquired capability or validated symbolic rules. See `manifest.json` and `evidence.json` for selection and physical execution evidence.

Replay in the same bounded simulation benchmark:

```bash
.venv-skill-lab/bin/humanoid-lab run --skill skill_library/experimental_ordered_push_20261126/horizon_2/skill.json --config skill_library/experimental_ordered_push_20261126/horizon_2/replay_development.json --observation-mode onboard_vision --output outputs/skill_lab/new_replay
```
