# System Version Evolution, Unseen-Scene Comparison & Coverage Report

- Recorded: 2026-12-03
- Base code commit: `0a982f9`
- Active local VLM backend: `Qwen3-VL-2B-Instruct` (`89644892e4d85e24eaac8bacfd4f463576704203`)
- Drop-in OpenAI API backend: `gpt-6.2` (`humanoid_skill_lab/configs/llm.json`, ready for 1-flag switch once API key is refreshed)
- Machine-readable summary: [`reports/system_version_evolution_summary.json`](system_version_evolution_summary.json)
- Promoted Protocol v2.0 skill package: [`skill_library/dex3_tabletop_v2/`](../skill_library/dex3_tabletop_v2/)

## Executive Summary

Across **118 physical MuJoCo Warp episodes** (90 frozen held-out evaluations across 3 versions + 16 disjoint development exploration episodes + 12 Protocol v2.0 physical stress-test episodes):

- **v1 → v2** raised held-out task completion from **15/27 (55.6%) to 22/27 (81.5%)** (**+25.9 pp**), achieving **10/10 (100%)** across all 5 realistic textured objects (H1), **7/8 (87.5%)** across 4 reconstructed rooms including 3 unseen homes (H2), **3/6 (50.0%)** on overlapping H2 `pick_place` of round/tall objects (up from 0/6), **2/3 (66.7%)** on continuous 4-step Horizon-4 `ordered_sort` (up from 0/3), **3/3 (100%)** negative controls, and **30/30 (100%)** safety with 0 falls.
- **v2 → v3** (demo-guided Round 2 using a live Wan 2.6 generated human demonstration and a retrieved real-world robotics video) scored **21/27 (77.8%)** overall (**+22.2 pp** vs. v1, **-3.7 pp** vs. v2) with **3/3** controls and **30/30** safety. It achieved **mixed gains**: unlocking tall cylindrical `can` H2 placement (`overlapping_h2_place` rose from **3/6 → 4/6, +16.7 pp**) and fixing `office carton+orange` H4 sorting, while a global `-8 mm` lateral placement adjustment and lower `orange` grasp height regressed 1 `orange` H1 trial and 2 H4 releases.
- **Promotion decision**: Under strict global promotion, **`v2_recovered_per_object` is the promoted release (`22/27 = 81.5%`)**. `v3_demo_guided` is retained as diagnostic evidence showing that `can`'s center-of-mass grasp height (`0.048 m`) should be adopted surgically without altering `orange` or global lateral placement.

## Frozen Version Comparison (Matched 30-Trial Held-Out Matrix)

| Cohort | v1 Baseline | v2 (Promoted) | v3 (Demo-Guided Candidate) | v1 → v2 Gain | v2 → v3 Delta |
| --- | :---: | :---: | :---: | :---: | :---: |
| Object Coverage H1 (`pick`, 5 objects × 2 seeds) | 8 / 10 (80.0%) | **10 / 10 (100.0%)** | 9 / 10 (90.0%) | **+20.0 pp** | -10.0 pp |
| Unseen Scenes Same Task H2 (`carton→tray`, 4 scenes × 2 seeds) | 7 / 8 (87.5%) | **7 / 8 (87.5%)** | **7 / 8 (87.5%)** | 0.0 pp | 0.0 pp |
| Overlapping Skills H2 (`apple`/`orange`/`can` → `tray`, 6 trials) | 0 / 6 (0.0%) | 3 / 6 (50.0%) | **4 / 6 (66.7%)** | **+50.0 pp** | **+16.7 pp** |
| Horizon 4 `ordered_sort` (2-object continuous, 3 trials) | 0 / 3 (0.0%) | **2 / 3 (66.7%)** | 1 / 3 (33.3%) | **+66.7 pp** | -33.3 pp |
| **Total Held-Out Tasks (27 trials)** | **15 / 27 (55.6%)** | **22 / 27 (81.5%)** | **21 / 27 (77.8%)** | **+25.9 pp (+7)** | **-3.7 pp (-1)** |
| Negative Controls (hidden obj / empty grasp / hidden tray) | 3 / 3 (100%) | 3 / 3 (100%) | 3 / 3 (100%) | Maintained | Maintained |
| Safety (0 falls, within 150 N unintended contact limit) | 29 / 30 (1 preflight block) | **30 / 30 (100%)** | **30 / 30 (100%)** | Clean | Maintained |

## Unseen-Scene Comparison (Same Task vs. New Overlapping Tasks)

### Same Task Across Unseen Reconstructed Rooms (`pick_place carton → tray`, H2)

| Scene | Scene Type | v1 Baseline | v2 (Promoted) | v3 (Candidate) |
| --- | --- | :---: | :---: | :---: |
| `office` (`worldlabs_scene`) | Reference captured desk | 2 / 2 | 2 / 2 | 2 / 2 |
| `japanese_modern` | Unseen modern house | 2 / 2 | 1 / 2 (`stabilize`) | 1 / 2 (`carry`, 1 retry) |
| `coastal` | Unseen coastal house | 1 / 2 (`stabilize`) | **2 / 2** | **2 / 2** |
| `urban` | Unseen urban apartment | 2 / 2 | **2 / 2** | **2 / 2** |
| **Unseen-Room Subtotal (3 unseen rooms)** | **6 trials** | **5 / 6 (83.3%)** | **5 / 6 (83.3%)** | **5 / 6 (83.3%)** |

### Same Skill Reused on New Overlapping Tasks & Higher Horizons

| Task Family | Shared / New Skills | Horizon | v1 Baseline | v2 (Promoted) | v3 (Candidate) |
| --- | --- | :---: | :---: | :---: | :---: |
| Single-object `pick` (5 objects: `apple`, `banana`, `orange`, `can`, `carton`) | `pick` | 1 | 8 / 10 (80.0%) | **10 / 10 (100.0%)** | 9 / 10 (90.0%) |
| `pick_place` on `carton` across 4 scenes | `pick` + `place` | 2 | 7 / 8 (87.5%) | **7 / 8 (87.5%)** | 7 / 8 (87.5%) |
| `pick_place` on new object geometries (`apple`, `orange`, `can`) | `pick` (reused) + `place` (new geometry dynamics) | 2 | 0 / 6 (0.0%) | 3 / 6 (50.0%) | **4 / 6 (66.7%)** |
| Continuous 2-object `ordered_sort` (`office` + unseen `japanese_modern`) | `pick(1)→place(1)→pick(2)→place(2)` | 4 | 0 / 3 (0.0%) | **2 / 3 (66.7%)** | 1 / 3 (33.3%) |

## Version-by-Version Improvements, Gains & Full Cost Ledger

| Stage / Version | Key Changes Introduced | Dev / Eval Episodes | Model Proposals / Demo Calls | Perception Calls (Latency) | Sim Time (s) | Wall Time (s) | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **v1_baseline** (eval) | Uniform baseline (`fwd=0.11`, `h=0.06`, no retry, no rims, no overrides) | 30 held-out | 0 | 62 (`116.1 s`) | 704.0 s | 808.2 s | 15/27 (55.6%), 3/3 ctrl |
| **Round 1 Dev Explore** (`v1 → v2`) | 12 mm ceramic tray rims, `+2 s` settle window, clean distractor strip, VLM selection over `contact_retry` + per-object bounded offsets | 8 dev (disjoint `s101`) | 2 VLM selects (`4.3 s`) | 27 (`42.3 s`) | 325.6 s | 339.8 s | Selected `v2_cand_a` (2/4 hard dev vs. 1/4 uniform) |
| **v2_recovered_per_object** (eval) | Frozen v2: `contact_retry` (`+20 mm` setback, `-10 mm` height) + per-object offsets + low release (`25 mm`) | 30 held-out | 0 | 65 (`122.1 s`) | 873.0 s | 934.1 s | **22/27 (81.5%, +25.9 pp), 3/3 ctrl, 30/30 safe (PROMOTED)** |
| **Wan 2.6 Demo + LLM Tasks** | Live Wan 2.6 human demo keyframe (`28.5 s`) + 5 grounded LLM tasks (`9.8 s`) + retrieved ARX demo | 0 | 1 Wan 2.6 + 3 VLM task calls | — | 0.0 s | 38.3 s | Advisory demos & tasks verified with SHA-256 provenance |
| **Round 2 Demo-Guided Explore** (`v2 → v3`) | Demo-conditioned VLM selection adding CoM grasp height for tall `can` (`0.048 m`), `-8 mm` lateral placement, `3.2 s` carry | 8 dev (disjoint `s101`) | 2 VLM selects (`1.9 s`) + 2 cue extractions (`6.6 s`) | 20 (`35.0 s`) | 223.4 s | 253.9 s | Selected `v3_cand_a` (3/4 hard dev; unlocked `can`) |
| **v3_demo_guided** (eval) | Frozen v3 candidate evaluated on matched 30-trial matrix | 30 held-out | 0 | 68 (`126.9 s`) | 879.0 s | 931.5 s | 21/27 (77.8%, `can` H2 unlocked; unpromoted due to -1 net vs. v2) |

## Reproduction

```bash
# Run any frozen version on the 30-trial held-out matrix (swap --vision-snapshot for --llm-config + --bashrc when OpenAI key is ready):
PYTHONPATH=/tmp/agentic-warp-only:/tmp/agentic-qwen-overlay .venv-skill-lab/bin/python -u scripts/run_coverage_evolution.py \
  --version v2_repro \
  --program skill_library/dex3_tabletop_v2/skill.json \
  --output outputs/repro_v2 \
  --vision-snapshot /home/lhy/.cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203 \
  --device cuda
```
