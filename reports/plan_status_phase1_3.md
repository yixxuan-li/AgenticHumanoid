# Plan Finish Status Report — Phases 1–3 & Realistic Robot Rendering

- Recorded: 2026-12-02
- Base commit: `a7718a400e73f1caafaedc18a88574de6bc33d20`
- Configured OpenAI model: `gpt-6.2` (`humanoid_skill_lab/configs/llm.json`)
- Ablation backend retained: local `Qwen3-VL-2B-Instruct` (`--vision-snapshot` / `--model`)

## Status Summary

| Workstream | Implementation | Verification | Status |
| --- | --- | --- | --- |
| Phase 1: Credential-isolated OpenAI worker (`gpt-6.2`, modes `propose`/`perceive`/`plan`/`select`) | Complete | Unit tests passed (91/91 in MuJoCo 3.11 & 4.0.1); live API probe blocked by expired key | Implemented, live API check pending refreshed key |
| Phase 2: OpenAI API perception (`perception/tabletop.py`, `run_pick.py`, `evaluate_tabletop_pick.py`) + Qwen3-VL ablation | Complete | Unit tests passed (grounding, `null` abstention, region grounding, Qwen ablation); live API pick pending key | Implemented, live API check pending refreshed key |
| Phase 3: OpenAI API planning & `instruct` grounding (`symbolic/openai_planner.py`, `instructions.py`, `generate_dex3_task.py`, `study_dex3_box_acquisition.py`, `recheck_dex3_reference.py`) + Qwen3-VL ablation | Complete | Unit tests + CLI preview + syntax checks passed; live API planning pending key | Implemented, live API check pending refreshed key |
| Realistic robot self-visualization (`perception/robot_visuals.py`, `warp_scene.py`, `scalebfm.py`, `integrations/tabletop.py`) | Complete | Verified visually (head RGB + overview) and physically via full closed-loop Warp Dex3 transfer (`success: true`, 0 retries) | Verified |
| Phase 4: Unify realistic tabletop multi-step `pick` + `place` + recovery + symbolic composition | Pending | Scheduled after live Phase 1–3 verification | Pending |
| Post-plan system freeze, unseen-scene & overlapping-skill evaluation, and exploration-improvement loop | Pending | Held until full plan (Phases 1–4) is implemented and verified | Pending |

## Implemented Changes

### Phase 1 — OpenAI API Worker (`gpt-6.2`)
- [`humanoid_skill_lab/configs/llm.json`](../humanoid_skill_lab/configs/llm.json): updated default model to `gpt-6.2`.
- [`humanoid_skill_lab/exploration/gpt_client.py`](../humanoid_skill_lab/exploration/gpt_client.py): added shared `request_json(...)` plus `perceive(...)`, `plan(...)`, and `select(...)` methods with `image_detail` control, `input_image_sha256`, `prompt_sha256`, credential-leak scrubbing, and sanitized error reporting. Extended `worker(..., mode=...)` for `propose`, `perceive`, `plan`, and `select`.
- [`humanoid_skill_lab/exploration/llm_worker.py`](../humanoid_skill_lab/exploration/llm_worker.py): reusable credential-isolated subprocess invoker (`invoke_worker`).
- [`humanoid_skill_lab/exploration/proposer.py`](../humanoid_skill_lab/exploration/proposer.py) and [`humanoid_skill_lab/cli.py`](../humanoid_skill_lab/cli.py): wired `llm-worker --mode {propose,perceive,plan,select}` and added `--llm-config`, `--bashrc`, `--no-llm-planner`, and optional `--vision-snapshot` ablation to `agentic-humanoid instruct`.

### Phase 2 — System Perception via OpenAI API (Qwen3-VL Retained as Ablation)
- [`humanoid_skill_lab/perception/tabletop.py`](../humanoid_skill_lab/perception/tabletop.py): migrated `ground(...)` to use the isolated OpenAI `perceive` worker by default (`image_detail="high"`), added `target_kind="region"` support for flat placement destinations, retained `{"box": null}` negative-control abstention, and kept `--vision-snapshot` (`local_vision.predict`) as an explicit ablation path.
- [`scripts/run_pick.py`](../scripts/run_pick.py) and [`scripts/evaluate_tabletop_pick.py`](../scripts/evaluate_tabletop_pick.py): defaulted tabletop perception to `--llm-config` (`gpt-6.2`) + optional `--bashrc`, kept `--vision-snapshot` as ablation, and logged `perception_backend` and `perception_model` in `metrics.json` and `summary.json`.

### Phase 3 — System Planning via OpenAI API (Qwen3-VL Retained as Ablation)
- [`humanoid_skill_lab/symbolic/openai_planner.py`](../humanoid_skill_lab/symbolic/openai_planner.py): added `plan_instruction(...)` with strict deterministic validation against declared catalog objects, registered surfaces, and skill tasks, plus `generate_symbolic_task(...)` behind `screen_task(...)` supporting OpenAI API (default) and local Qwen3-VL (ablation).
- [`humanoid_skill_lab/instructions.py`](../humanoid_skill_lab/instructions.py): wired `agentic-humanoid instruct` to `plan_instruction(...)` (with `--no-llm-planner` deterministic fallback).
- [`scripts/generate_dex3_task.py`](../scripts/generate_dex3_task.py), [`scripts/study_dex3_box_acquisition.py`](../scripts/study_dex3_box_acquisition.py), and [`scripts/recheck_dex3_reference.py`](../scripts/recheck_dex3_reference.py): migrated default planning/selection to OpenAI API (`--llm-config` + `--bashrc`) while retaining `--model` for local Qwen3-VL ablation.

### Realistic Robot Self-Visualization
- Root causes fixed:
  1. `scene_reconstruction/scalebfm.py` previously disabled headlight lighting and applied flat `robot_review_unlit` (`emission=0.8`) whenever `photo_ownership.json` was present.
  2. `g1_29dof_dex3.xml` rendered duplicate `group=0` collision meshes/spheres on top of `group=1` visual STL meshes in `rgb_groups=(0, 1, 2)`.
  3. `WarpSceneCamera` had shadows disabled (`use_shadows=False`) and `samples_per_pixel=1`, and tabletop fruit had `emission=0.8`.
- Fixes implemented:
  - [`humanoid_skill_lab/perception/robot_visuals.py`](../humanoid_skill_lab/perception/robot_visuals.py): adds 3-point indoor directional lighting (key with shadows, cool fill, rim) + balanced headlight; moves duplicate robot collision geoms (`group=0`) to collision-only `group=3` without altering collision physics (`contype`/`conaffinity` preserved); assigns non-emissive PBR-style Unitree G1 materials (`g1_shell_metal`, `g1_dark_chassis`, `g1_dex3_palm`, `g1_dex3_grip`) with MuJoCo Warp sentinel `geom.rgba=(0.5, 0.5, 0.5, 1.0)`.
  - [`humanoid_skill_lab/perception/warp_scene.py`](../humanoid_skill_lab/perception/warp_scene.py): enabled `use_shadows=True`, `samples_per_pixel=2`, and `shadow_light_fraction=0.45` on the RGB render context.
  - [`humanoid_skill_lab/integrations/tabletop.py`](../humanoid_skill_lab/integrations/tabletop.py): lowered apple/banana `emission` from `0.8` to `0.06` with natural fruit specularity.
  - [`scene_reconstruction/scalebfm.py`](../scene_reconstruction/scalebfm.py) and [`scripts/run_pick.py`](../scripts/run_pick.py): enabled `realistic_robot=bool(args.splats)`.

## Verification Results

1. **Software & Boundary Test Suite** ([`humanoid_skill_lab/tests/test_openai_perception_planning.py`](../humanoid_skill_lab/tests/test_openai_perception_planning.py) + full suite):
   - MuJoCo 3.11.0 (`.venv-skill-lab`): **91 passed, 0 failed**.
   - MuJoCo 4.0.1 + Warp 1.19.0 (`PYTHONPATH=/tmp/agentic-warp-only`): **91 passed, 0 failed**.
   - `py_compile` on all modified scripts and `git diff --check`: **passed**.
2. **CLI Tabletop Preview**:
   - `agentic-humanoid instruct --preview --no-llm-planner "pick the apple from the desk"`: **passed** (`placement_verified_at_reset: true`, `perception_backend: openai_api`).
3. **Realistic Robot Rendering & Closed-Loop Warp Physics Regression**:
   - Visual check frames saved under `outputs/tabletop/verify_phase1_3_robot_visuals/` (`office_head_rgbd.png`, `office_overview.png`, `japanese_modern_head_grasp.png`).
   - Closed-loop Warp physics transfer in `japanese_modern` (`outputs/verify_phase1_3_dex3_realistic/metrics.json`): **`success: true`**, `safe: true`, `max_lift_m: 0.180 m`, `final_xy_error_m: 0.025 m`, all gates passed (`grasp`, `lift`, `carry`, `release`, `stabilize`), 0 contact retries.
4. **Live OpenAI API Connectivity Blocker**:
   - `OPENAI_API_KEY` is unset; `GPT_API_KEY` in `~/.bashrc` returned `HTTP 401 invalid_request_error (code: expired_secret_key)` when probed against `gpt-6.2`.
   - **Action required**: update `OPENAI_API_KEY` (or `GPT_API_KEY`) in `~/.bashrc` (or current environment) with a valid key.

## Next Steps (Once API Key Is Refreshed)
1. Re-run live `gpt-6.2` verification for Phases 1–3:
   - `agentic-humanoid instruct --preview --bashrc "grab the red fruit on the desk"` and refusal check (`"open the fridge"`).
   - Live `gpt-6.2` tabletop pick check on `apple` and `banana` + negative controls (`--hide-marker`, `--empty-grasp`).
   - Live `gpt-6.2` symbolic task generation (`scripts/generate_dex3_task.py`).
2. Implement and verify **Phase 4** (realistic tabletop multi-step `pick` + `place` + recovery + symbolic composition in the captured office).
3. Re-check full plan finish status, fix any gaps uncovered during live checks, and freeze/save the completed system version.
4. Run the post-plan evaluation suite:
   - Compare same-task execution across unseen scenes and new tasks with overlapping skills (plus local Qwen3-VL ablation).
   - Summarize into an evaluation report, then run the exploration → improvement → save agent version → held-out test loop.
