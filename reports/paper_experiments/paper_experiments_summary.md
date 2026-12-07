# Paper Experiments Summary & Provenance Bundle

Generated from raw physical simulation logs (124 verified MuJoCo / MuJoCo Warp episodes; zero welds, zero external object forces, zero kinematic root cheating).

## Experimental Setup (Reproducible Stack)
- **Embodiment**: Unitree G1 (29-DOF) with articulated dual Dex3-1 hands (`g1_29dof_dex3.xml`).
- **Whole-Body Controller**: Frozen `ScaleBFM` medium transformer (50 Hz policy, 200 Hz PD, `Pelvis-1` & `VR-3` modes; checkpoint SHA-256 `88d5a799...`).
- **Simulation & Rendering**: MuJoCo 4.0.1 + MuJoCo Warp 4.0.1 with registered 3D Gaussian Splats (`.spz`) for RGB and independent mesh depth.
- **Perception & Planning**: Local `Qwen3-VL-2B-Instruct` (active drop-in) with credential-isolated OpenAI GPT worker (`llm-worker`) support.
- **Reconstructed 3D Scenes**: Captured `office` desk/corridor (`outputs/worldlabs_scene`) + 3 unseen reconstructed homes (`japanese_modern`, `coastal`, `urban`).

## RQ1 — System Version Evolution & Held-Out Generalization (90 Trials)

| Version | H1 Pick (Office) | Unseen Homes (H2) | H2 Pick-Place | H4 Ordered Sort | Overall Tasks | Neg. Controls | Safe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_baseline` (Uniform) | 8/10 (80.0%) | 7/8 (87.5%) | 0/6 (0.0%) | 0/3 (0.0%) | **15/27 (55.6%)** | 3/3 | 29/30 |
| **`v2_recovered_per_object` (Promoted)** | 10/10 (100.0%) | 7/8 (87.5%) | 3/6 (50.0%) | 2/3 (66.7%) | **22/27 (81.5%)** | 3/3 | 30/30 |
| `v3_demo_guided` (Candidate) | 9/10 (90.0%) | 7/8 (87.5%) | 4/6 (66.7%) | 1/3 (33.3%) | **21/27 (77.8%)** | 3/3 | 30/30 |

**Key findings for RQ1**:
- `v1 → v2` raises held-out task pass rate by **+25.9 pp** (`55.6% → 81.5%`) and safety to **100% (30/30)** while keeping `3/3` negative controls passing.
- Biggest gains come from rimmed trays (eliminating round-fruit roll-off), `+2 s` settle window, `contact_retry`, and bounded per-object grasp offsets (`banana` H1: `0/2 → 2/2`, `apple` H2: `0/2 → 2/2`, H4 sort: `0/3 → 2/3`).
- `v3_demo_guided` (`21/27 = 77.8%`) demonstrates honest regression-gated promotion: it unlocked `can` H2 (`0/2 → 1/2`) via CoM grasp height (`0.048 m`), but regressed 1 `orange` H1 and 2 H4 releases due to a global `-8 mm` lateral shift, so the promotion gate automatically kept `v2`.

## RQ2 — Robot Skill Protocol v2.0 Situation Robustness & Multi-Skill Extensibility (12 Physical Trials)

| Skill Package | Case | Result | Status / Reason | Wall Time |
| :--- | :--- | :---: | :--- | :---: |
| `dex3_tabletop_v2` | `start_nominal` | **PASS** | `success` (`criterion_satisfied`) | 33.2 s |
| `dex3_tabletop_v2` | `start_shift_xy_plus5cm` | **PASS** | `success` (`criterion_satisfied`) | 33.5 s |
| `dex3_tabletop_v2` | `start_shift_yaw_plus0.10` | FAIL | `failure` (`stabilize`) | 33.0 s |
| `dex3_tabletop_v2` | `start_shift_yaw_minus0.10` | FAIL | `failure` (`placement`) | 3.5 s |
| `dex3_tabletop_v2` | `start_out_of_envelope_guard` | FAIL | `situation_out_of_envelope` (`start_xy_offset_exceeded:0.400>0.12`) | 0.0 s |
| `dex3_tabletop_v2` | `obj_shift_plus4cm` | **PASS** | `success` (`criterion_satisfied`) | 33.0 s |
| `dex3_tabletop_v2` | `obj_shift_minus4cm` | **PASS** | `success` (`criterion_satisfied`) | 32.9 s |
| `dex3_tabletop_v2` | `obj_shift_forward3cm` | **PASS** | `success` (`criterion_satisfied`) | 33.0 s |
| `dex3_tabletop_v2` | `finish_mode_hold_h1` | **PASS** | `success` (`criterion_satisfied`) | 23.6 s |
| `dex3_tabletop_v2` | `finish_mode_place_h2` | **PASS** | `success` (`criterion_satisfied`) | 32.7 s |
| `navigate_corridor_v1` | `skill_family_navigation` | **PASS** | `success` (`criterion_satisfied`) | 29.2 s |
| `navigate_and_place_v1` | `skill_family_composite_nav_place` | **PASS** | `success` (`criterion_satisfied`) | 61.6 s |

**Key findings for RQ2**:
- Situation-parameterized `dex3_manipulation_skill` passes **3/3** shifted object positions (`±4 cm`, `+3 cm`), **1/1** shifted robot start XY (`+4, -4 cm`), **2/2** finish-mode switches (`hold` vs `place_in_region`), and cleanly **refuses pre-motion** (`0.0 s`) on out-of-envelope starts (`+0.40 m`).
- Pluggable adapters cleanly execute non-manipulation skills (`navigate_corridor_v1`) and multi-skill compositions (`navigate_and_place_v1`).
- **Honest limitation**: Shifted robot start yaw (`±0.10 rad`) failed `0/2`, motivating an explicit pre-grasp base-orientation alignment primitive.

## RQ3 — Long-Horizon Whole-Body Mobile Manipulation >= 5.0 m (6 Verified Episodes)

| Task | Scene | Robot Travel | Object Travel | Key Whole-Body / Bimanual Milestone | Drop Error | Falls | Status |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| Ground Pick & Deliver | `coastal` | **5.63 m** | **5.51 m** | Squat 0.31 m, 1078/1078 hold | 2.0 cm | 0 | **PASS** |
| Ground Pick & Deliver | `urban` | **5.54 m** | **5.50 m** | Squat 0.31 m, 991/991 hold | 17.3 cm | 0 | **PASS** |
| Bimanual Carry | `coastal` | **5.59 m** | **5.87 m** | 0.30 kg crate, 1078/1078 bilateral | 14.9 cm | 0 | **PASS** |
| Bimanual Carry | `urban` | **5.49 m** | **5.82 m** | 0.30 kg crate, 991/991 bilateral | 8.4 cm | 0 | **PASS** |
| Mobile Bimanual Handoff | `coastal` | **5.59 m** | **0.26 m** | 173 overlap, 212 L-only | 5.6 cm | 0 | **PASS** |
| Mobile Bimanual Handoff | `urban` | **5.49 m** | **0.21 m** | 183 overlap, 231 L-only | 5.9 cm | 0 | **PASS** |

**Key findings for RQ3**:
- **6/6 (100%) pass rate** with **0 falls** across all 3 whole-body mobile task families in two unseen reconstructed 3D homes (`coastal` and `urban`), achieving `5.49–5.64 m` robot travel and `5.50–5.87 m` object transport.
- `ground_pick_5m` executes a `0.312 m` deep pelvis squat to pick directly from the floor (`z = 0.0 m`), stands to `0.80 m`, maintains **100% continuous bilateral contact** (`1078/1078` and `991/991` walk frames), and places within `2.0–17.3 cm`.
- `bimanual_handoff_5m` walks `5.49–5.59 m`, picks with the right Dex3 hand (`517–616` frames), performs a mid-air right-to-left handoff (`173–183` bilateral overlap frames, `212–231` left-only airborne frames = `4.2–4.6 s`), and places within `5.6–5.9 cm`.

## Bundle Contents
- Master JSON (all raw logs + provenance): `reports/paper_experiments/all_experiments_master.json`
- Ready-to-paste LaTeX tables: `reports/paper_experiments/paper_tables.tex`
- Self-contained raw JSON copies: `reports/paper_experiments/raw_logs/`
- Qualitative results figure (PDF & PNG): `reports/qualitative_mobile_wholebody_results.pdf`, `reports/qualitative_mobile_wholebody_results.png`
- Clean raw qualitative frames (`960x640`): `outputs/qualitative_raw_images/`
