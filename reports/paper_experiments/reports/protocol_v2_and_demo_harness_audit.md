# Robot Skill Protocol v2.0 Robustness, Multi-Skill Extensibility & Demonstration Harness Audit

- Recorded: 2026-12-03
- Test suite status: **95/95 unit & boundary tests passing** in both MuJoCo 3.11.0 and MuJoCo 4.0.1 / Warp 1.19.0
- Physical evaluation evidence: [`results/coverage_evolution/protocol_v2_robustness/protocol_robustness_summary.json`](../results/coverage_evolution/protocol_v2_robustness/protocol_robustness_summary.json)

## 1. Is the Skill Protocol Robust to Different Task Situations?

### Audit of Legacy Protocol v1.0
Inspection of [`humanoid_skill_lab/skills/protocol.py`](../humanoid_skill_lab/skills/protocol.py) revealed three structural gaps in Protocol v1.0:
1. **Fixed `const` input bindings**: v1.0 rejected any object/target name other than hardcoded `"object"` / `"target"`.
2. **No explicit situation/envelope contract**: Shifted robot start positions, headings, out-of-reach objects, or unsupported task finish criteria had no pre-motion envelope gate.
3. **Single fixed finish criterion**: v1.0 could not parameterize a single skill package across multiple finish configurations (e.g., `hold` vs. `place_in_region` vs. `ordered_sort` vs. `reach_goal`).

### Upgrade Implemented (Protocol v2.0, 100% Backward-Compatible with v1.0)
In [`protocol.py`](../humanoid_skill_lab/skills/protocol.py) and [`protocol_adapters.py`](../humanoid_skill_lab/skills/protocol_adapters.py):
- Added **typed dynamic inputs** (`binding`, `string_list`, `pose_xy`, `pose_xyz`, `pose_se2`, `number`, `boolean`, `finish_config`, plus legacy `const`).
- Added **`situation_contract` pre-motion gating** (`check_situation_envelope`): checks `start_pose_envelope` (`max_xy_offset_m`, `max_yaw_offset_rad`), `object_pose_envelope`, `max_object_reach_m` against live belief poses, and `supported_finish_modes`. Out-of-envelope situations fail cleanly before motion with `status="situation_out_of_envelope"`.
- Added **template substitution** (`visible({object})`, `dex3_{finish_config}`) so preconditions and independent finish assessment adapt cleanly to every invocation.

### Physical MuJoCo Warp Stress-Test Results (10 / 12 Passed)

| Category | Case | Protocol Status | Reason | Wall Time |
| --- | --- | :---: | --- | ---: |
| Robot Start Position | `start_nominal` (`[0, 0, 0]`) | **success** | `criterion_satisfied` | 33.2 s |
| Robot Start Position | `start_shift_xy_plus5cm` (`[+4 cm, -4 cm, 0]`) | **success** | `criterion_satisfied` | 33.5 s |
| Robot Start Heading | `start_shift_yaw_plus0.10` (`+0.10 rad`) | failure | `stabilize` | 33.0 s |
| Robot Start Heading | `start_shift_yaw_minus0.10` (`-0.10 rad`) | failure | `placement` (desk/chair start contact) | 3.5 s |
| Envelope Safety Guard | `start_out_of_envelope_guard` (`+0.40 m`) | **situation_out_of_envelope** | `start_xy_offset_exceeded:0.400>0.12` | **0.0 s** |
| Object Position | `obj_shift_plus4cm` (`+4 cm`) | **success** | `criterion_satisfied` | 33.0 s |
| Object Position | `obj_shift_minus4cm` (`-4 cm`) | **success** | `criterion_satisfied` | 32.9 s |
| Object Position | `obj_shift_forward3cm` (`+3 cm`) | **success** | `criterion_satisfied` | 33.0 s |
| Finish Configuration | `finish_mode_hold_h1` (`orange`, `hold`) | **success** | `criterion_satisfied` | 23.6 s |
| Finish Configuration | `finish_mode_place_h2` (`orange`, `place_in_region`) | **success** | `criterion_satisfied` | 32.7 s |

**Finding**: Shifted object positions (`3/3`), finish-mode switching (`2/2`), XY start shifts (`±4–5 cm`), and pre-motion out-of-envelope rejection (`0.0 s`) are physically robust. Yaw shifts (`±0.10 rad`) mark the current operating boundary and motivate adding a pre-grasp `orient_to_pose` alignment step inside the composite skill.

## 2. Is the Skill Protocol Robust to Extended / Heterogeneous Skill Families?

### Upgrade Implemented
Replaced the hardcoded `impl["kind"] == "stage_program"` restriction with a **pluggable `SkillAdapter` registry** (`register_adapter`, `get_adapter`) supporting:
1. `stage_program` — existing Protocol v1.0 rubber-hand push/orient packages ([`push_active_perception_20261126`](../skill_library/push_active_perception_20261126/), [`push_camera_20261124`](../skill_library/push_camera_20261124/)).
2. `navigation_skill` — map/waypoint humanoid navigation ([`skill_library/navigate_corridor_v1/`](../skill_library/navigate_corridor_v1/)).
3. `dex3_manipulation_skill` — parameterized Dex3 pick/place/sort ([`skill_library/dex3_tabletop_v2/`](../skill_library/dex3_tabletop_v2/)).
4. `composite_skill` — heterogeneous multi-skill chains ([`skill_library/navigate_and_place_v1/`](../skill_library/navigate_and_place_v1/)).
5. External custom adapters — verified in [`test_protocol_v2_and_demo_harness.py`](../humanoid_skill_lab/tests/test_protocol_v2_and_demo_harness.py) by registering an `articulated_drawer_skill` adapter with zero edits to `protocol.py`.

### Physical Verification Through Unified `protocol.run(...)`
- **`skill_family_navigation`** (`navigate_corridor_v1` in `outputs/worldlabs_scene`): **`status=success`** (`29.2 s`).
- **`skill_family_composite_nav_place`** (`navigate_and_place_v1` chaining real MuJoCo corridor navigation → real MuJoCo Warp Dex3 `carton → tray` placement): **`status=success`** (`61.6 s`).

## 3. LLM-Generated Tasks & Human Demonstration Retrieval / Generation Harness

### Implemented Capabilities
- **LLM Task Generation** ([`demo_harness.py::generate_llm_tasks`](../humanoid_skill_lab/exploration/demo_harness.py)): Draws grounded multi-horizon tasks from the VLM (`Qwen3-VL` active / `gpt-6.2` drop-in), validates against the object/tray catalog, and completes diversity via bounded VLM selection. Live run produced 5 grounded tasks across horizons 1, 2, and 4 ([`generated_tasks.json`](../results/coverage_evolution/llm_generated_tasks/generated_tasks.json)).
- **Human Demonstration Generation & Retrieval** ([`demonstration_providers.py`](../humanoid_skill_lab/exploration/demonstration_providers.py), [`acquire_human_demo.py`](../scripts/acquire_human_demo.py)):
  - Added `generate_human_demo_video` (DashScope Wan I2V) + `generate_keyframe` (DashScope `wan2.6-image`) + `retrieve_local_demonstration` (token-matched verified local demo library), all strictly tagged `"usage": "advisory_only"` with SHA-256 digests.
  - **Live Wan 2.6 generation**: Successfully generated a realistic human hand demonstration keyframe conditioned on our captured-office head-camera view (`28.5 s`, `request_id: eb24014c-a3ed-91bc-b04d-5609ffdd8d27`, `outputs/human_demos/office_tabletop_wan26_v2/generated_keyframe/frame_00.jpg`). Note: `wan2.6-i2v` hit an upstream TLS EOF after 60 s on this network and fell back cleanly to the verified local demonstration library.
- **Improved Skill-Improvement Harness** ([`explore_tabletop_version.py`](../scripts/explore_tabletop_version.py), [`demo_harness.py`](../humanoid_skill_lab/exploration/demo_harness.py)):
  - Extracts structured motion cues from human demonstration frames (`extract_demonstration_cues`), feeds them with episodic failure telemetry into VLM candidate selection, evaluates on disjoint dev splits, and exports verified Protocol v2.0 skill packages with `demonstration_provenance`.
  - In Round 2, demo-guided exploration improved hard dev success from **2/4 → 3/4** and unlocked held-out tall cylindrical `can` placement (**3/6 → 4/6** on overlapping H2 tasks), while strict global promotion protected against regressions and kept `v2_recovered_per_object` (`22/27`) as the promoted release.
