# Reconstructed office manipulation test plan

See the [reconstructed lift curriculum](RECONSTRUCTED_LIFT_CURRICULUM.md) for the 90% object and position gate and 85% scene transfer gate.

This page describes the historical green-square benchmark. See [Manipulation V2](MANIPULATION_V2.md) for the general language and fixed-mode experiments.

Run two stationary Dex3 tasks at the reconstructed office desk. The simulator sets up the apple, square and fixed-base robot. The agent receives the operator's instruction and the initial head-camera RGB image and selects a supported task. The controller uses current head RGB-D, robot and camera calibration, joint encoders and timing. The simulator evaluates contact, lift and placement independently. All cases use the same controller parameters.

| Trial | Instruction | Pass condition |
| --- | --- | --- |
| Lift and hold | Lift the red apple and keep holding it. | Hand contact and continuous lift of at least 50 mm for the final second |
| Pick and place | Put the red apple on the green square. | Hand contact, a lift of at least 50 mm held for at least one second, then release with the apple settled inside the square for at least 0.25 s |
| Shifted destination | Put the red apple on the green square. | Same placement criteria with the square moved by 45 mm |
| Hidden-object control | Lift the red apple and keep holding it. | Stop before the first physics step because the target or its support cannot be established |

The apple uses the tabletop catalog's generated textured mesh and convex collision hull. The green square marks the placement region. Both camera views render RGB from registered Atlas Gaussian splats and dynamic meshes. The head camera renders metric depth from meshes in a separate pass, and MuJoCo uses the calibrated desk collider and the apple hull for contact physics. The fixed base isolates arm and grasp performance. Ground pickup, bimanual carry, and handoff remain separate cross-scene acceptance tests.

## Run the matrix

```bash
uv pip install --target /tmp/reconstructed-hybrid-runtime --python .venv-skill-lab/bin/python \
  mujoco-core==4.1.0 mujoco-warp==4.0.1 warp-lang==1.19.0
PYTHONPATH=/tmp/reconstructed-hybrid-runtime .venv-skill-lab/bin/python \
  scripts/evaluate_reconstructed_manipulation.py --bashrc --video \
  --output /tmp/reconstructed-manipulation-astra
```

The benchmark requests `gpt-6.3-astra` from the OpenAI API and stops each trial before motion if planning fails. Omit `--bashrc` when the API key is already exported. Use `--controller-only` with a fresh output directory to diagnose the physics using the prescribed task intent. Each run writes a summary, and each physical rollout writes independent metrics.

The API-driven benchmark uses GPT-6.3 Astra to ground the requested object in the full current head image. The local controller segments the returned foreground points using depth continuity inside the box, verifies the grasp surface and controls the robot. Each query uses the current frame. Missing, ambiguous and occluded detections leave the target absent, and an API error ends the trial as an agent error. The simulation waits for each synchronous query, so these runs measure simulation-time behavior.

Use `--controller-only --detector astra` to evaluate detection without API task planning. The original controller-only baseline defaults to the local detector. Use `--detector local` to compare the original detector with API task planning enabled.

The hybrid renderer requires CUDA and the registered `outputs/worldlabs_viewer/room.spz` asset. The `--video` flag saves a synchronized MP4 for each rollout, with the third-person view on the left and the onboard head-camera view on the right.

During approach, the controller estimates the target from a connected depth-supported region in the current image. It uses calibrated robot meshes to check whether candidate arm poses would block rays to that detection. If the target disappears, it may retrace a bounded sequence of recent encoder poses from the open-hand approach. The default requires a fresh detection before advancing.

The benchmark defaults to ScaleBFM mode 1 (`UMI-2`). The two references are wrist position and orientation in the robot base frame. The left wrist holds a calibrated standby pose, and the right wrist follows the onboard RGB-D approach. ScaleBFM drives the 29 body joints at 50 Hz while the Dex3 finger controller handles grasp and release. The level fixed-base fixture supplies a known upright reference. Use `--control joint-pd` to rerun the joint-PD baseline.

Use `--cartesian-wrist-reference` to run the development candidate that sends a rate-limited base-frame wrist pose directly to mode 1. During a visibility dropout, it computes a retreat pose from the oldest recent encoder sample in its bounded approach history. This candidate requires separate physical acceptance before it becomes the default. The repeatable improvement workflow is in [Iterate Humanoid Skills](../skills/iterate-humanoid-skills/SKILL.md).

Use `--occluded-finish` to test the final-grasp exception. The estimate expires after 300 ms, and the candidate accepts at most 55 mm of remaining wrist travel. Current depth must agree with the calibrated arm on at least four target rays, show no exposed depth that contradicts the target, and support clearance on both sides of the remaining wrist path. `--active-view-retry` tests a different wrist approach after reacquisition, drawing on the active-perception principle in [HuG](https://www.alphaxiv.org/abs/2611.01659). The runner records each reason for accepting or refusing an occluded finish.

## Depth-conditioned apple reach experiment

Pass `--depth-trajectory` to the apple benchmark with a fresh output directory. At each approach update in the reach phase, the candidate checks five poses on the proposed joint interpolation against the current depth image. The check samples a wrist envelope and rejects candidates with conflicting or unavailable depth. It is a screening test for the final reach, with the existing approach and grasp controllers around it.

Visible trials also export `sam3d_input.npz` containing the onboard RGB image, RGB-D-derived object mask, calibrated intrinsics, and metric pointmap in the SAM 3D camera convention. The artifact is for a matched reconstruction experiment. The benchmark currently evaluates depth screening independently of SAM 3D inference.

For the round-target side-grasp comparison, run the same matrix with `--cartesian-wrist-reference --depth-trajectory --side-grasp left` and then with `--side-grasp right` in a fresh output directory. The skill fits the visible depth surface in the current frame and uses a nominal round-object radius when curvature is poorly constrained. The final wrist path still has to pass the separate depth screen. The chosen side is a trial input shared by every case in the matrix.

The experimental `--depth-prefix` checks shorter initial segments when the full path is blocked. The experimental `--depth-detour` tries depth-checked retreat waypoints relative to the measured wrist. A retreat cannot satisfy the grasp-settling gate. When all candidates fail, `reach_depth_blockers.json` records which conflicting depth samples agree with calibrated robot geometry. This comparison is diagnostic and never authorizes motion into unobserved space.

For the simulator-only RGB-D side-grasp ablation, use `--cartesian-wrist-reference --side-grasp right` without `--depth-trajectory`. This omits the projected wrist-path rejection while retaining current-frame target and support estimates. Use `--index-pinch` to align and monitor the thumb and index finger as a matched pair and `--thumb-delay .46` to reproduce the delayed-closure candidate. The separate `--latch-index-pinch` and `--preserve-lift-wrist` options test holding the finger command on measured resistance and holding the measured wrist orientation on lift. The independent contact and lift evaluator stays the same.

The successful stationary lift configuration uses `--cartesian-wrist-reference --side-grasp right --index-pinch --level-pinch --thumb-delay .46 --preserve-lift-wrist`. The `--level-pinch` option estimates a pinch from calibrated distal collision meshes and aligns the line between the fingers toward horizontal. It still localizes the apple from onboard RGB-D.

For the full four-case fixed-base office matrix, add `--level-place` to that configuration. The placement controller fits the green square in current RGB-D, uses depth to account for foreground occlusion, and prefers a fully observed outline when available. It refits the held apple from current depth, gradually reduces the hover height with lateral error, and uses bounded waist pitch to reach the placement surface. It keeps the same physical acceptance thresholds and allows up to 3.5 s after release for the apple to settle.

The [office-apple-mode1-v1 baseline](../reports/office_apple_skill_baseline.json) records the passing controller-only command, input fingerprints, physical metrics, and local video paths.

## Frozen controller transfer

The office baseline was recorded at commit `5bca711d7ef1f8c875f18e0bbf650ba4085ab984`. To repeat its transfer experiment, use the same controller flags for every run. Supply `--scene-dir` for Coastal or Urban and omit it for the original office desk. Use `--object apple` or `--object orange` to choose the generated fixture asset and corresponding task instruction. The simulator places the robot and props at the first screened workcell in the scene bundle. The workcell data is used for fixture setup, outside inference.

```bash
PYTHONPATH=/tmp/reconstructed-hybrid-runtime .venv-skill-lab/bin/python \
  scripts/evaluate_reconstructed_manipulation.py --controller-only \
  --cartesian-wrist-reference --side-grasp right --index-pinch --level-pinch \
  --level-place --thumb-delay .46 --preserve-lift-wrist \
  --scene-dir outputs/dex3_comparison_v2/scenes/coastal --object apple \
  --output /tmp/office-apple-mode1-transfer-coastal-apple
```

The transfer matrix measures the fixed-base controller and its current red-target detector. The Coastal and Urban workcell tables are 50 mm lower than the office desk, so scene transfer here includes a support-height change. Each run repeats lift and hold, nominal placement, shifted placement, and the hidden-object control. A hidden-object stop is a meaningful negative control for an object that the controller detects with the object present.

The [transfer report](../reports/office_apple_skill_transfer.json) records all 24 trial outcomes. The office apple passed all three visible tasks. The Coastal apple lost its grip at the start of lift. Urban stopped before motion because the side surface could not be verified, including in the hidden controls. Those controls failed the original reason-code criterion.

## Height-conditioned reach and transfer candidates

Use `--stabilize-low-reach` with the side-grasp and Cartesian wrist settings to test waist stabilization when the wrist reference computed from current RGB-D falls below a fixed base-frame height. The controller maintains the waist reference through closure and lift. Use `--gentle-transfer` independently to test a slower wrist reference and torso slew during placement. Both candidates use shared parameters across scenes and retain the physical acceptance criteria.

## Stationary cart push

```bash
PYTHONPATH=/tmp/reconstructed-hybrid-runtime .venv-skill-lab/bin/python \
  scripts/evaluate_onboard_cart_push.py --output /tmp/reconstructed-cart-push
```

The cart task requests an 80 mm forward push by default. It uses a generated wheeled cart, current head RGB-D to identify its handle, and ScaleBFM mode 1 to move the wrists. The evaluator measures actual cart displacement and hand contact independently. Hidden-handle and blocked-route controls must stop before motion. Use `--detector astra` to enable the same semantic candidate selection for the handle. Use `--bimanual` to test paired wrist references motivated by [ForPC](https://www.alphaxiv.org/abs/2611.08664). This trial uses stationary wrist commands and does not reproduce ForPC's force-policy training or walking controller.
