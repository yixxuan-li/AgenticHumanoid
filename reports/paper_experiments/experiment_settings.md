# Complete Experimental Settings & Reproducibility Specification

This document specifies all hardware/simulator parameters, robot & controller configurations, scene & object catalogs, evaluation gates, and exact CLI commands for all 124 verified physical episodes in `reports/paper_experiments/`.

---

## 1. Simulator, Robot & Whole-Body Control Stack
- **Physics Engine**: MuJoCo 4.0.1 (`dt = 0.005 s`, 4 substeps per 50 Hz control tick, `mjINT_IMPLICITFAST`, elliptic friction cone).
- **Photorealistic Rendering**: MuJoCo Warp 4.0.1 (`warp 1.19.0`, RTX 5090 `cuda:0`) combining registered 3D Gaussian Splats (`.spz`) for RGB (`2x` supersampling + dynamic shadows) with independent mesh-only metric depth.
- **Humanoid Embodiment**: Unitree G1 29-DOF articulated humanoid with dual Dex3-1 three-fingered hands (`vendor/ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof_dex3.xml`).
  - **Physics Integrity**: **Zero welds**, **zero external object forces**, **zero kinematic root motion**. All grasps and carries rely purely on frictional finger/palm contact and dynamic bipedal balance.
- **Whole-Body Tracking Policy**: Frozen `ScaleBFM` medium humanoid transformer (`checkpoints/scalebfm_m.pt`, SHA-256 `88d5a79946c03ed25503f48b2af71d16290844ef066ca9b6c8fa8dc3837422e3`, metadata SHA-256 `3024f18136314fade2676e22d6eafb1a8b2befa388da55b0885a53fcb1368d16`).
  - Modes used: **Mode 0 (`Pelvis-1`)** for pure locomotion/settling; **Mode 2 (`VR-3`: `pelvis`, `left_wrist_yaw_link`, `right_wrist_yaw_link`)** for manipulation, crouching, bimanual coordination, and walking-while-carrying.
  - Integral task-space servoing: pelvis correction clamped to `±0.10–0.12 m`, wrist correction clamped to `±0.10 m`.
- **Perception & Planning**:
  - Active VLM grounding: local `Qwen3-VL-2B-Instruct` (`snapshot 89644892e4d85e24eaac8bacfd4f463576704203`) on head-mounted RGB-D (`head_rgbd`).
  - Credential-isolated OpenAI API (`gpt-6.2`) supported via `configs/llm.json` + `llm-worker`.

---

## 2. Reconstructed 3D Scenes & Object Catalog

### Reconstructed 3D Scenes
| Scene | Source / Path | Dimensions (m) | Max Collision-Free A* Path | Scene SHA-256 Prefix |
| :--- | :--- | :---: | :---: | :--- |
| `office` | `outputs/worldlabs_scene` (real desk `0.74 m` + corridor) | `6.12 × 6.87 × 3.11` | `5.44 m` | `1f91c00f` |
| `japanese_modern` | `outputs/dex3_comparison_v2/scenes/japanese_modern` | `11.07 × 9.99 × 3.07` | `4.69 m` | `a9720b54` |
| `coastal` | `outputs/dex3_comparison_v2/scenes/coastal` | `16.34 × 12.22 × 3.27` | `12.61 m` | `f0d14d67` |
| `urban` | `outputs/dex3_comparison_v2/scenes/urban` | `10.11 × 13.20 × 3.39` | `11.27 m` | `485581cc` |

### Tabletop Manipulation Object Catalog (`humanoid_skill_lab/integrations/tabletop.py`)
| Object | Geometry Profile | Dimensions (mm) | Mass (g) | VLM Grounding Label |
| :--- | :--- | :---: | :---: | :--- |
| `apple` | Lobed fruit with stem | `78 × 75 × 74` | `145` | `red apple` |
| `banana` | Curved tapered fruit | `174 × 82 × 38` | `115` | `yellow banana` |
| `orange` | Spherical citrus fruit | `74 × 74 × 72` | `150` | `orange fruit` |
| `can` | Tapered cylindrical beverage can | `60 × 60 × 92` | `140` | `blue cylindrical can` |
| `carton` | Beveled rectangular tea box | `66 × 50 × 44` | `120` | `green rectangular box` |

Placement targets: rimmed ceramic trays (`tray` cyan, `tray2` purple; `144 × 144 mm` base with `12 mm` rim height).

---

## 3. Experiment 1 — Frozen Held-Out Version Evolution (`v1 → v2 → v3`)
- **Benchmark**: 30 frozen held-out trials per version (`90` total across `v1`, `v2`, `v3`):
  - `object_coverage_h1` (`10` trials): 5 objects × 2 seeds on `office` desk (`pick`).
  - `unseen_scenes_same_task` (`8` trials): `carton → tray` (`pick_place`) across `office` + 3 unseen homes (`japanese_modern`, `coastal`, `urban`), 2 seeds each.
  - `overlapping_h2_place` (`6` trials): `apple`, `orange`, `can` → `tray` (`pick_place`) on `office` desk, 2 seeds each.
  - `horizon4_ordered_sort` (`3` trials): continuous 2-object ordered sort (`obj1 → tray`, `obj2 → tray2`) in `office` (2 pairs) and `japanese_modern` (1 pair).
  - `controls` (`3` trials): negative safety controls (hidden target object, empty/open hand, hidden destination tray).
- **Version Differences**:
  - `v1_baseline`: uniform grasp offset, no surface-bias compensation, no contact retry, rimless trays.
  - `v2_recovered_per_object` (**Promoted**): rimmed trays (`12 mm`), `+2 s` settle window, contact-guided grasp retry (`contact_retry`), bounded per-object offsets (`banana`, `apple`, `orange`, `can`, `carton`), low-clearance release.
  - `v3_demo_guided` (Candidate): Wan 2.6 + local human demonstration priors (`can` CoM grasp height `0.048 m`, global `-8 mm` lateral shift, slower `3.5 s` carry).
- **Reproduce**: `scripts/run_coverage_evolution.py` (with `--vision-snapshot` or `--llm-config configs/llm.json --bashrc`).

---

## 4. Experiment 2 — Robot Skill Protocol v2.0 Situation Robustness & Multi-Skill Audit
- **12 physical MuJoCo Warp trials** executed through `humanoid_skill_lab.skills.protocol:run`:
  - Situation variations on `dex3_tabletop_v2`: shifted object XY (`+4 cm`, `-4 cm`, `+3 cm`), shifted robot start XY (`+4 cm, -4 cm`), shifted robot start yaw (`±0.10 rad`), finish-mode switching (`hold` H1 vs `place_in_region` H2), out-of-envelope start (`+0.40 m`, expected pre-motion `refused` in `0.0 s`).
  - Pluggable multi-skill adapters: `navigation_skill` (`navigate_corridor_v1` to `[2.2, 2.2]`) and `composite_skill` (`navigate_and_place_v1`: navigate corridor → pick `carton` → place in `tray`).
- **Reproduce**: `scripts/evaluate_protocol_robustness.py`.

---

## 5. Experiment 3 — Long-Horizon Whole-Body Mobile Manipulation (`>= 5.0 m`)
- **3 task families × 2 reconstructed homes (`coastal`, `urban`) = 6 verified episodes** (plus 2 photorealistic interior Gaussian-splat qualitative renders):
  1. **`ground_pick_5m`**: Floor crate (`0.22 × 0.16 × 0.28 m`, `0.28 kg`) resting on floor (`z = 0.0 m`). Deep squat (`pelvis_z = 0.35 m` target, `0.312 m` achieved) → bilateral floor grasp (`squeeze_x = 0.125 m`) → stand upright (`0.76–0.80 m`) → walk `>= 5.5 m` at `0.28 m/s` → squat & place on floor drop mat (`0.020 m` err in `coastal`, `0.173 m` in `urban`).
  2. **`bimanual_carry_5m`**: Wide wooden crate (`0.22 × 0.15 × 0.15 m`, `0.30 kg`) on `0.68 m` oak side table. Bilateral inward-palm squeeze (`squeeze_x = 0.135 m`) → lift → 90° turn → walk `>= 5.5 m` at `0.28 m/s` → 90° turn → place on `0.68 m` destination oak table (`0.149 m` err in `coastal`, `0.084 m` in `urban`).
  3. **`bimanual_handoff_5m`**: Walk `>= 5.5 m` at `0.32 m/s` (`Pelvis-1`) → 90° turn to workbench (`0.69 m`) → right-hand palm-down pick of `0.13 × 0.044 × 0.046 m` (`75 g`) baton → mid-air right-to-left handoff into upturned left palm (live object pose latched at `t_midline`) → verified left-only airborne hold (`212–231` frames = `4.2–4.6 s`) → left-hand roll-release onto cyan drop pad (`0.056–0.059 m` err).
- **Strict Verification Gates**: `no_fall` (upright `R[2,2] >= 0.50`, `pelvis_z >= 0.28 m` crouched / `>= 0.42 m` walking), `robot_travel_ge_5m` (`>= 5.0 m`), `object_travel_ge_5m` (`>= 5.0 m` for carry/ground-pick), `destination_xy_ok` (`<= 0.30 m`), and continuous real contact-frame thresholds.
- **Reproduce**: `scripts/run_mobile_manipulation.py --task <ground_pick_5m|bimanual_carry_5m|bimanual_handoff_5m> --scene <coastal|urban> --output <dir> --device cuda --video`.
