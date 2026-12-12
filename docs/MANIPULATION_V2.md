# Onboard manipulation V2

Run from the repository root with the [hybrid runtime](RECONSTRUCTED_MANIPULATION_PLAN.md), registered scene assets, the ScaleBFM medium checkpoint, CUDA and an exported `OPENAI_API_KEY` or `GPT_API_KEY`. The runner calls the OpenAI API for a structured preflight, a validated plan and current-frame supervision. It sends the instruction and unannotated onboard RGB. API calls incur charges. Use `--dry-run` to write the matrix and freeze manifest without rendering or calling the API.

The [validation report](../reports/manipulation_v2/README.md) covers the initial panel and the mobile revision. Neither passed physical acceptance. The current CLI runs experimental version 2.2. See the [matched mobile trials](../reports/manipulation_v2/v22-mobile.md). The original study logs and code snapshots are under `outputs/manipulation-v2-20261212/` on the evaluation machine.

## Run an experiment

```bash
export PYTHONPATH=/tmp/ah-hybrid-deps
.venv-skill-lab/bin/python scripts/evaluate_manipulation_v2.py \
  --scene office --task pick_place --object orange --relation inside \
  --instruction "Place the orange fruit inside the cyan tray." \
  --scalebfm-mode 1 2 --output /tmp/v2-tray
.venv-skill-lab/bin/python scripts/report_manipulation_v2.py \
  /tmp/v2-tray --output /tmp/v2-tray/report.md
```

Use a fresh directory for each experiment. The default matrix covers all task, scene and mode combinations with orange, can, carton and banana where the task uses a payload. The smaller `--validation` panel pairs each task with one payload across all four scenes. It includes 64 supported and 32 unsupported rows. For an independent shape comparison, specify one task and multiple objects without `--validation`. Use `--fixed` for diagnostic trials and `--hidden` for a negative control. Select a matching fixture when supplying your own instruction. The evaluator uses the requested task, object and relation as its independent specification.

```bash
.venv-skill-lab/bin/python scripts/evaluate_manipulation_v2.py \
  --validation --workers 3 --output /tmp/v2-panel
.venv-skill-lab/bin/python scripts/evaluate_manipulation_v2.py \
  --fixed --scene office --object apple can carton banana --task lift_hold \
  --scalebfm-mode 1 2 --output /tmp/v2-shapes
```

A worker exits after one trial so its Warp textures are released. Start with the default of one worker on GPUs with limited memory. The CLI records runtime exceptions separately from model and policy outcomes.

A single rollout uses pelvis mode 0, wrist mode 1 or pelvis and wrists mode 2 for every policy update. Explicit locomotion requires mode 0 or 2. Manipulation requires mode 1 or 2. Mode 1 gets no pelvis reference. A fixed-base result does not establish balance.

## Inference and scoring

The skill receives a validated task, a fresh head-camera observation, robot calibration and joint positions. All current geometry is expressed in the robot base. Direct grounding returns normalized boxes and foreground points, visibility, shape and semantic attributes. Metric depth flood fill, principal axes and a local surface normal supply shape estimates. Grasp ranking uses span, reachable distance, observed obstacles and visibility. Only returns matching robot-only ray casting can be removed as self-observations. The controller does not reuse a lost detection. Stage retries use fresh images and are capped at three per stage.

The default placement fixture uses a table. The other fixtures use an open cyan tray and a cup reference. The placement screen samples a support ring around the estimated footprint. Release opens the fingers, withdraws the wrist and requests fresh verification. Two separated-at-destination observations provide a qualitative onboard check. The independent evaluator measures sustained physical support, separation, settling speed and center distance. The handoff receiver is represented by a fixed receiving surface. This is a simulator proxy for contact transfer.

Mobile tasks use a short swept footprint with observed floor tiles and payload clearance. Unobserved routes may stop before the first step. A stage command is rate-limited at 50 Hz using joint feedback. Semantic decisions occur at stage boundaries and retries. Walking and mobile approach refresh the floor normal and height every 20 ms from head depth. Walking also recomputes the swept footprint at each update and ramps the horizontal reference over 250 ms. The pelvis-only and combined modes use different gains because the combined mode also tracks the wrists. Both use identical settings across scenes.

During mobile approach, each wrist goal is limited to 12 cm beyond its measured encoder position before the usual rate limit. Mode 2 tracks the requested crouch with at most 4 cm of vertical correction per reference. If the estimated upright component drops below 0.80, the trial stops with `balance_limit`. This ends the simulation without testing whether the robot can regain balance. A low approach can account for available leg flexion. Closing requires a reachable candidate from current encoders. A missed grasp, visibility loss or lack of balance can prevent the placement controller from being exercised.

The simulator constructs fixtures and supplies calibrated sensors. External frames are recorded only for review. The physical evaluator reads contact and motion independently. Lift requires 50 mm of height gain with contact for one second. Placement also requires 250 ms of supported, settled release. Physical success is primary. The historical 13/24 baseline uses different cases and should be retained separately.

## Evidence and revision

`freeze.json` records code, checkpoint and command fingerprints. `summary.json` is updated after each trial. Each trial includes a synchronized side-by-side MP4, plan, decision requests and responses, API timing, stage geometry and candidates when available, control references, and evaluation metrics. Provider failures and runtime errors are separate from physical scores.

For a revision, inspect the first failing stage, choose one measurable mechanism and rerun the identical development cases in a new directory. Compare command tracking, physical contact and retention before testing transfer with unchanged settings. Reject changes that improve an intermediate measure while failing the required physical outcome. Keep the [original benchmark](RECONSTRUCTED_MANIPULATION_PLAN.md) available for historical comparisons.
