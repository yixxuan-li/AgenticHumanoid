# AgenticHumanoid

One system combines **World Labs Atlas scene reconstruction**, shared frozen
**ScaleBFM control**, and **editable humanoid skill exploration**. The previous
reconstruction, splat viewer, MuJoCo/Isaac exports and navigation workflows are
retained. The skill layer adds online ScaleBridge references, onboard RGB-D,
GPT proposals, symbolic knowledge and independent validation.

See [the merged system and version comparison](docs/MERGED_SYSTEM.md),
[the robot skill protocol](docs/ROBOT_SKILL_PROTOCOL.md),
[the skill guide](docs/SKILL_LAB.md), and
[the development record](docs/DEVELOPMENT_RECORD.md). `agentic-humanoid` is the
combined command; `humanoid-lab` remains a compatible alias.

The [reconstructed lift curriculum](docs/RECONSTRUCTED_LIFT_CURRICULUM.md)
tests five objects at multiple tabletop positions and gates transfer on
physical retention. See the [trial results](reports/reconstructed_lift/README.md).

The [manipulation V2 experiments](docs/MANIPULATION_V2.md) use GPT-6.3 Astra
for direct image grounding and stage supervision. The [validation report](reports/manipulation_v2/README.md)
compares the three fixed ScaleBFM modes and documents the failed physical acceptance tests.

Robot behavior packages live in [`skill_library/`](skill_library/), with
`skill.contract.json`, executable stage programs and measured evidence. Agent
workflow instructions live separately in [`skills/`](skills/). See the
[robustness results](docs/ROBUSTNESS_RESULTS_20261126.md),
[study work log](docs/ROBUSTNESS_WORK_LOG.md) and
[coverage report](reports/skill_coverage_20261126.json) for independent-start,
object, task-horizon and public-scene tests; a saved package is not automatically
a verified capability.

```bash
UV_PROJECT_ENVIRONMENT=.venv-skill-lab uv sync --frozen --extra test
.venv-skill-lab/bin/agentic-humanoid doctor
.venv-skill-lab/bin/agentic-humanoid scene --scene outputs/worldlabs_scene
```

Run the current physical MuJoCo navigation and in-place pick-and-place
benchmarks from the repository root using the
[onboard trial commands](docs/ONBOARD_SKILL_ITERATIONS.md#reproduce-the-physical-trials).
The acceptance table in that log shows which physical cases still need to pass.
The reconstructed-room navigation and probe launchers stop before execution
because their former controllers required simulator poses or preset routes.
For reconstruction/export dependencies, install the optional locked group with
`UV_PROJECT_ENVIRONMENT=.venv-skill-lab uv sync --frozen --extra test --extra reconstruction`.
Isaac Lab retains its separate runtime installation. The commands below remain
available for reconstruction and engine-specific operations.

Video-to-scene reconstruction with **World Labs Atlas**, followed by calibrated
MJCF/USD export and ScaleBFM whole-body control in MuJoCo and Isaac Lab.
The World Labs workflow replaces the earlier VGGT reconstruction.

The current local scene is `outputs/worldlabs_scene/`, and the native Gaussian
splat viewer is `outputs/worldlabs_viewer/`. Generated assets, model weights,
vendor sources, API responses, credentials and delivery archives are ignored by
Git. A fresh checkout contains source, the input video, the reusable skill and
sanitized validation reports; reconstruct or restore the local bundle to obtain
scene assets.

See [the reconstruction results](reports/WORLDLABS_RESULTS.md) for the actual
pipeline, metrics and limitations. Absolute scale currently assumes a **0.74 m
table height**, pending a real measurement. Original furniture is static;
one added free cube supports physics checks. Navigation succeeded in both
engines. Picking in this Atlas room, symbolic skill discovery and real-robot
transfer have not been validated.

## Scene-independent mobile skills

Mobile skill versions must use the same executable behavior and parameters across
scenes. Do not use scene-specific configuration, including preset corridors,
start or goal coordinates keyed by scene, or scene-specific grasp, gait, timing,
and recovery settings. During inference, use only onboard sensor observations
and state derived from them. Task instructions may supply a goal without
leaking privileged scene state. See [the strict inference rules](AGENTS.md).

When a task omits start and goal locations, select them deterministically from
clearance in the current onboard observation. Check robot and payload
clearance along the route and at both manipulation endpoints. If the current
observation cannot establish a feasible corridor, return
`no_feasible_corridor` before motion.

The six recorded Coastal and Urban passes came from the retired runner with
predefined corridors and a global collision grid. The onboard-only versions
still need physical validation in those layouts and in an additional
reconstructed scene with the same controller configuration.

## Reusable reconstruction skill

Use [worldlabs-scene-reconstruction](skills/worldlabs-scene-reconstruction/SKILL.md)
for another capture. It includes portable tools for frame selection, resumable
API stages, floor/scale calibration, simulator export, local splat viewing and
physics checks. Follow [its workflow](skills/worldlabs-scene-reconstruction/references/workflow.md)
for installation and commands. Copy the skill folder to `~/.codex/skills/` to
install, or use the locally installed skill as `$worldlabs-scene-reconstruction`.
The official `worldlabs` CLI handles Atlas jobs. The API does not provide the
simulator physical parameters, articulation or downstream robot control.

Build a standalone skill archive after editing maintained tools:

```bash
python scripts/package_worldlabs_skill.py
# Offline portability and simulator checks; no paid API calls.
.venv/bin/python scripts/verify_worldlabs_skill.py
```

The archive is `deliverables/worldlabs-scene-reconstruction.zip`. Office-specific
mesh corrections remain separate from the generic toolbox.

## Open the local scene

```bash
python3 -m http.server 8870 --bind 127.0.0.1 --directory outputs/worldlabs_viewer
.venv/bin/python scripts/view_scene.py --scene outputs/worldlabs_scene/scene.xml --fast-exit
.venv/bin/python scripts/worldlabs_scene.py status --stage splats
.venv/bin/python scripts/validate_worldlabs_mujoco.py
scripts/run_isaac.sh scripts/validate_worldlabs_isaac.py \
  --scene outputs/worldlabs_scene/scene.usda --headless --fast-exit
```

The splat viewer needs no API key after download. For API work, use CLI login,
`WLT_API_KEY`, or an authorized ignored first-line `worldlabs` credential file.
Raw operation responses can include private signed URLs; keep them local.

## ScaleBFM control

The shared controller tools use the released medium checkpoint from
[ScaleBFM](https://github.com/zengweishuai/ScaleBFM), with pinned source revision,
checkpoint and deployment metadata. The adapter supplies task mode, three
history states and six future reference states at 50 Hz; physics/PD run at
200 Hz. The physical MuJoCo navigation benchmark supplies the controller with
head-camera-derived attitude and current joint encoder readings. Archived
ScaleBFM launchers for MuJoCo and Isaac Lab fail closed at the onboard inference
boundary. Raw upstream mode indices are model conditioning labels.

Set up reconstruction dependencies with `pip install -r requirements.txt` in a
Python environment. Isaac Lab requires its own compatible installation;
`scripts/run_isaac.sh` accepts `ISAAC_PYTHON` and `ISAAC_LIBSTDCXX` for local paths.
Fetch the pinned WBC source and weights separately:

```bash
python scripts/bootstrap_sources.py --isaac
python scripts/download_ranges.py \
  https://huggingface.co/WeishuaiZeng/ScaleBFM/resolve/main/checkpoint/humanoid_transformer_m/model_22200.pt \
  checkpoints/scalebfm_m.pt --workers 8 --chunk-mb 4 \
  --sha256 88d5a79946c03ed25503f48b2af71d16290844ef066ca9b6c8fa8dc3837422e3
curl -fL https://huggingface.co/WeishuaiZeng/ScaleBFM/resolve/main/compiled_checkpoint/humanoid_transformer_m/linux/model_22200_tensorrt_metadata.json \
  -o checkpoints/scalebfm_m_metadata.json
```

Expected metadata SHA-256:
`3024f18136314fade2676e22d6eafb1a8b2befa388da55b0885a53fcb1368d16`.
Robot USD layers can be regenerated with `scripts/import_dex3_isaac.py` when
needed; inspect that script's options for the local Isaac runtime.

The legacy map-based router and ScaleBFM runners are retired. Current
MuJoCo trials use head-camera RGB-D and joint encoders. See the
[onboard skill iteration log](docs/ONBOARD_SKILL_ITERATIONS.md)
for the navigation and manipulation results.

The [version 5 figure notes](docs/FIGURES_V5.md) document the native MuJoCo
teaser and system diagram, using the reconstructed office and official G1 URDF.
The figure poses are authored illustrations; they do not change the experimental
results or controller validation status.

The [version 6 figure notes](docs/FIGURES_V6.md) describe native Isaac Sim
Gaussian rendering of the same office, including source splat conversion,
URDF-derived visual poses, and the approximate tabletop occlusion proxy.

See [onboard exploration](docs/ONBOARD_EXPERIMENT.md) for the bounded RGB-D
skill experiment and the source cleanup record.

The [scene and position sweep](docs/SCENE_POSITION_TEST.md) adds movable task
objects to the captured room and evaluates the frozen skill at multiple
placements and headings, with actual results and blocked cases recorded.

### Give the simulated G1 instructions

```bash
.venv-skill-lab/bin/agentic-humanoid instruct
```

Type `help` for the supported phrases, such as `face left`, `push`,
`push 2 goals`, and `reach`. Tasks run in a screened workcell in the
reconstructed Freiburg desk scene by default. Use
`--scene freiburg1_room` or `--scene freiburg3_long_office_household` to
select another capture. Each run prints its outcome and saves metrics,
onboard video, and an overview video under `outputs/instruction_runs/`.
Pass a phrase on the command line for a single run. For example, run
`agentic-humanoid instruct --preview "face left"` to inspect the selected task
and scene configuration before simulating.

### Pick a realistic object from the captured desk

The tabletop pick benchmark uses the existing office desk in
`outputs/worldlabs_scene`. The initial catalog contains procedurally generated,
textured apple and banana meshes. Both are movable bodies. The head-mounted
camera uses the registered Gaussian room for RGB, composites the moving props,
and renders depth from meshes. The Dex3 policy grounds the requested object
with a local Qwen3-VL snapshot and head RGB-D. Independent telemetry scores the
grasp, lift, and hold.

Run from the repository root in an environment with MuJoCo Core and MuJoCo
Warp 4.0.1, Warp 1.19.0, CUDA, the ScaleBFM dependencies and checkpoint, and
Transformers with support for Qwen3-VL. Use a pinned local vision snapshot.
The existing instruction environment also supports the placement preview.

```bash
agentic-humanoid instruct --preview "pick the apple from the desk"
agentic-humanoid instruct --device cpu --no-video --vision-snapshot /path/to/snapshot \
  "pick the apple from the desk"
python scripts/evaluate_tabletop_pick.py --vision-snapshot /path/to/snapshot \
  --output outputs/tabletop/evaluation
```

The preview verifies settled placement. A run saves the composed MJCF,
asset hashes, paired RGB and depth frames, camera poses, and physical telemetry.
Use the [simulated skill exploration skill](skills/simulated-skill-exploration/SKILL.md)
to propose additional tasks and compare skill revisions. The [tabletop evaluation report](reports/tabletop_pick.md) records the held-out results and reproduction command.
