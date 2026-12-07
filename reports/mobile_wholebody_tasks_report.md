# Whole-Body Mobile Manipulation Report (>= 5 m Tasks)

All episodes below ran in full MuJoCo physics using the Unitree G1 29-DOF humanoid with dual Dex3-1 hands (`g1_29dof_dex3.xml`), frozen `ScaleBFM` Mode 2 (`VR-3`) & Mode 0 (`Pelvis-1`) whole-body tracking, and real frictional contacts (no welds, no external object forces, no kinematic root cheating) across two reconstructed 3D home scenes (`coastal` and `urban`).

## Verified Results Summary (6/6 = 100%)

| Task | Scene | Robot Travel | Object Travel | Key Whole-Body / Bimanual Metrics | Drop-off XY Error | Fall | Status |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **`ground_pick_5m`** (floor squat pick → stand → 5.5 m carry → floor place) | `coastal` | **5.635 m** | **5.506 m** | Squat pelvis `0.312 m` → stand `0.799 m`, `1078/1078` (100%) bilateral hold frames during walk, `158` dest pad frames | **0.020 m** | No | **PASS** |
| **`ground_pick_5m`** | `urban` | **5.537 m** | **5.502 m** | Squat pelvis `0.312 m` → stand `0.800 m`, `991/991` (100%) bilateral hold frames during walk, `157` dest pad frames | **0.173 m** | No | **PASS** |
| **`bimanual_carry_5m`** (two-handed crate lift → 90° turn → 5.5 m carry → 90° turn → table place) | `coastal` | **5.595 m** | **5.872 m** | `0.22 × 0.15 × 0.15 m` (`0.30 kg`) crate, `1078/1078` (100%) bilateral walk contact, `355` dest pad frames | **0.149 m** | No | **PASS** |
| **`bimanual_carry_5m`** | `urban` | **5.492 m** | **5.823 m** | `991/991` (100%) bilateral walk contact, `min_obj_z = 0.849 m`, `253` dest pad frames | **0.084 m** | No | **PASS** |
| **`bimanual_handoff_5m`** (5.5 m walk → right-hand pick → mid-air R→L handoff → left-hand place) | `coastal` | **5.594 m** | **0.263 m** (across bench) | `616` right-pick frames (`0.906 m` lift), `173` bilateral overlap frames, `212` left-only airborne frames (`4.24 s`), `96` dest pad frames | **0.056 m** | No | **PASS** |
| **`bimanual_handoff_5m`** | `urban` | **5.492 m** | **0.215 m** (across bench) | `517` right-pick frames (`0.890 m` lift), `183` bilateral overlap frames, `231` left-only airborne frames (`4.62 s`), `100` dest pad frames | **0.059 m** | No | **PASS** |

## Skill Packages & Code Artifacts
- Core whole-body mobile controller & task definitions: `humanoid_skill_lab/skills/wholebody_mobile.py`
- CLI runner: `scripts/run_mobile_manipulation.py`
- Robot Skill Protocol v2.0 adapter (`wholebody_mobile_skill`): `humanoid_skill_lab/skills/protocol_adapters.py`
- Exported skill packages:
  - `skill_library/ground_pick_5m_v1/`
  - `skill_library/bimanual_carry_5m_v1/`
  - `skill_library/bimanual_handoff_5m_v1/`
- Rollout videos & keyframes:
  - `outputs/mobile_manipulation/ground_pick_5m_v9/rollout.mp4` (`coastal`), `outputs/mobile_manipulation/ground_pick_5m_urban_v2/rollout.mp4` (`urban`)
  - `outputs/mobile_manipulation/bimanual_carry_5m_v3/rollout.mp4` (`coastal`), `outputs/mobile_manipulation/bimanual_carry_5m_urban/rollout.mp4` (`urban`)
  - `outputs/mobile_manipulation/bimanual_handoff_5m_v26/rollout.mp4` (`coastal`), `outputs/mobile_manipulation/bimanual_handoff_5m_urban_v9/rollout.mp4` (`urban`)
