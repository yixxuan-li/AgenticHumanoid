# Gaussian manipulation implementation status

The development base is commit `940286706dee778dfd1dc716de2718951c2f9d19`.
Reference workcell diagnostics use the Japanese modern scene and an authored
table, free cube and destination. Physical success requires opposed-finger
contact, lift, transfer, release and terminal stability. The independent
evaluator also checks fall detection and unintended contact.

| Milestone | Status | Evidence |
| --- | --- | --- |
| Japanese modern Gaussian RGB and mesh depth | Passed | Registered views at 320 × 240 with two million Atlas splats, MuJoCo Warp 4.0.1 and Warp 1.19.0 |
| Interactive free body | Passed | The block fell 0.112 m and changed 2,065 RGB pixels and 1,876 depth pixels |
| Dex3 reference single transfer | Physical diagnostic passed | `transfer_reference_recheck` used head RGB-D and native Warp physics. Lift 0.164 m, final XY error 0.024 m, no fall |
| Cross-workcell transfer | Physical diagnostic passed | `transfer_cross_native_thumb_first` retained opposed-finger contact during the 0.8 m route and placed the cube. Final XY error 0.018 m, no fall |
| Two-object sorting | Physical diagnostic passed | `transfer_sort_diagnostic` placed two cubes in the same episode with CPU physics and Warp rendering. Final XY errors 0.026 m and 0.014 m |
| Demonstration retrieval and generation | Live calls returned tracked frames | Revision-pinned ARX preview, Wan 2.6 keyframe conditioned on the reference view, manifests and hashes in `retrieved_transfer_demo` and `generated_transfer_demo_v2` |
| LVLM acquisition and rule validation | Pick and place validated | `acquire_dex3_local_v2`. Each action passed 3 independent native Warp cases and its contrastive checks. The version-2 rules store their action hashes |
| LLM task generation and checked composition | Four reference families passed | `dex3_reference_v1/acceptance.json`. Native Warp transfer, sorting, ordered stowing and held-object cross-workcell transfer with live observations and effect checks |
| Frozen comparisons and revisions | Complete | Both frozen rounds completed 13 cases. Reports, frozen configurations, code, checkpoints, scene assets and Agent identities are in `outputs/dex3_comparison_v1/` and `outputs/dex3_comparison_v2/` |

Each run directory is under `outputs/controller/pick/`. It contains metrics
and, where applicable, raw RGB, metric depth, full joint state, trajectory and
independent contact/pose telemetry. Initial failures are also preserved.
`rgbd_baseline_bfm` fell before reaching because the old spawn intersected
room colliders. Early cross-workcell attempts reached the arrival position
with the cube, then lost it during the wait or pushed it away while opening
the fingers. The successful diagnostic used an observed held pose for
placement and opened the thumb before the opposing fingers.

## Reproduction

Run the scene probe with MuJoCo Warp 4.0.1 in a separate environment from the
repository's locked MuJoCo 3.11 runtime.

```bash
python scripts/render_warp_scene.py \
  --scene outputs/house_skill_study/japanese_modern/native_scene \
  --splats outputs/atlas_modern_houses_new/japanese_modern/splats/refinedSplats_2000000.spz \
  --output /tmp/agentic-japanese-warp-probe --probe-block
```

Run the physical transfer from the repository root in the same Warp environment.

```bash
python scripts/run_pick.py --transfer --warp-physics \
  --scene outputs/house_skill_study/japanese_modern/native_scene/scene.xml \
  --workcell outputs/house_skill_study/japanese_modern/native_workcell.json \
  --splats outputs/atlas_modern_houses_new/japanese_modern/splats/refinedSplats_2000000.spz \
  --run-name dex3_reference_reproduction \
  --pose-servo --slow-grasp --wrist-forward-offset .14 --wrist-height-offset .06
```

Run `scripts/acquire_dex3_transfer.py` with the two demonstration manifests
and a pinned local Qwen3-VL snapshot to acquire the programs. Use
`scripts/recheck_dex3_reference.py` to validate held navigation and run all
four LLM-generated reference cases. The recheck writes an acceptance index
when every native Warp composition passes.

## Recheck and comparison

Record the source commit, dependency and controller versions, scene and asset
hashes, program and rule snapshot hashes, and the exact task split before any
unseen-scene runs. Compare the same task on the reference scene and unseen
scenes. Use a second cohort of new tasks that reuse some of the frozen
operators, and record the shared operators and the new goal structure per task.
Run the frozen version on both cohorts before tuning. Log full-task success,
subgoal progress, first failure stage, safety outcomes, and blocked workcells
with denominators. Keep scene screening distinct from executed successes.

Recheck the original acceptance gates after each fix. Save the revised version
separately and use fresh held-out tasks or scenes for its final assessment.

### Evaluation order

1. Finish and recheck the reference implementation. The completion gate covers
   live demonstration retrieval and generation, closed-loop head RGB-D Dex3
   acquisition, empirical rule validation, and continuous execution of
   LLM-generated transfer, sorting, and stowing tasks.
2. Save the completed system and agent version together with its frozen policies,
   rules, task definitions, provider settings, and dependencies. Reserve the
   unseen scenes and task cohorts before the baseline comparison.
3. Evaluate and report the baseline on both cohorts. Record the task and operator
   identities, scene IDs, trial counts, and individual outcomes so the comparison
   can be reproduced.
4. Diagnose failures on development cases, improve the system, and rerun its
   completion checks. Save a new version before testing it. Use fresh held-out
   cases for conclusions and repeat the cycle, keeping each version's report.

### Frozen baseline

The reference index covers four accepted physical compositions. The pick,
place and held-navigation rules each have three independent positive trials
and matched negative controls. Action revisions and the corresponding
evidence are recorded under `acquire_dex3_local_v2` and `dex3_reference_v1`.

The baseline snapshot is
`638ba7e219f41d158703c2f47119b2eede065ddf9753ebd0879bdcb43fb7d2da`.
It contains 3 Japanese modern reference trials, 6 unseen-scene trials across
Coastal and Urban, and 4 skill-reuse trials for reverse-order stowing and
selective sorting with a protected cube. The reference uses fitted Atlas
colliders. The two unseen scenes use local occupancy-derived collision
proxies registered to their splats. The comparison therefore includes a
difference in collision geometry construction in addition to the room change.

| Baseline cohort | Full successes | Safety gate passes |
| --- | ---: | ---: |
| Same task, Japanese modern | 1 / 3 | 3 / 3 |
| Same task, unseen Coastal and Urban | 2 / 6 | 6 / 6 |
| New task, partial skill reuse | 2 / 4 | 4 / 4 |

Coastal passed 2 / 3 and Urban passed 0 / 3. The two reverse-order
stowing cases each placed the first cube and failed the second grasp.
Both selective sorting cases placed the required cube and preserved the
other one. The baseline report and trial index are in
`outputs/dex3_comparison_v1/`.

### Development diagnosis and revision

The failed `baseline_left_forward` development run initially saw the block's
top at 0.741 m. An occluded observation was accepted at 0.711 m while the cube
rested on the table. The control target inherited the erroneous height and
the cube slipped before the required lift. The revised program checks the
size and height of the visible cube top against the authored workcell
geometry, fits the destination rectangle, and uses the median of recent
accepted observations. It retains the original controller and learned
numeric action parameters.

Across three matched development layouts, the complete two-step symbolic
dispatch passed in 1 / 3 baseline runs and 3 / 3 revised runs. All six passed
the safety gate. The `baseline_*` and `verified_surface_*` runs are in
`outputs/controller/pick/dex3_revision_dev/`. Version 3 passed its binding
trials and all four end-to-end reference rechecks. The repeated online
retrieval and generation manifests are under `outputs/dex3_revision_dev/`.

The revised version is sealed in `outputs/dex3_comparison_v2/freeze.json`
with digest
`5cbc087a6cb6073f0df4e64918c8c41c990a94c739dad7670dd25ee667b2579a`.
Its held-out cases use new object and destination offsets. The unseen
rooms use different screened workcell starts. The two formal rounds
therefore evaluate different split configurations. The matched development
cases are the direct check of the perception revision.

### Completed revised comparison

| Cohort | Baseline full successes | Revised full successes |
| --- | ---: | ---: |
| Same task, reference room | 1 / 3 | 3 / 3 |
| Same task, unseen rooms | 2 / 6 | 3 / 6 |
| New tasks with reused skills | 2 / 4 | 3 / 4 |

All 26 formal trials passed the recorded simulator safety checks. In the
revised split, Urban passed 3 / 3. Coastal's new workcell reached the grasp
gate in all three cases and failed to lift the cube. Both reverse-order
stowing cases passed. The remaining selective-sorting failure occurred at
release. The respective `report.md` and `report.json` files include results
by case and links to raw telemetry. Each frozen manifest digest and all 26
recorded trial metric digests were checked against the saved files.

The two snapshots retain identical Agent model weights. The revised
perception code and its action are version-bound separately. The generated
tasks use the scene vocabulary and validated operators. The local model
uses a constrained proposal when free-form output fails the task contract.
The software suite passes 81 tests.
