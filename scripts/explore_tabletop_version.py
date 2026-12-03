"""Model-guided development exploration over bounded tabletop skill revisions (disjoint dev split)."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.exploration.llm_worker import invoke_worker
from humanoid_skill_lab.skills.dex3_transfer import check_program
from scripts.run_coverage_evolution import run_case, save_json


def dev_cases():
    """Disjoint development seeds (101) targeting v1 failure modes: curved banana, round fruit place, tall can, H4 sort."""
    return [
        dict(id="dev_pick_banana_s101", cohort="dev", scene="office", task_type="pick",
             horizon=1, objects=["banana", "apple"], seed=101, control=None),
        dict(id="dev_place_apple_s101", cohort="dev", scene="office", task_type="pick_place",
             horizon=2, objects=["apple", "carton"], seed=101, control=None),
        dict(id="dev_place_can_s101", cohort="dev", scene="office", task_type="pick_place",
             horizon=2, objects=["can", "apple"], seed=101, control=None),
        dict(id="dev_sort_carton_orange_s101", cohort="dev", scene="office", task_type="ordered_sort",
             horizon=4, objects=["carton", "orange"], seed=101, control=None),
    ]


def candidate_pool(round_id):
    if round_id == 1:
        return [
            {
                "name": "v2_cand_a_retry_per_object",
                "program": {
                    "version": 2,
                    "pick": {
                        "forward_offset_m": 0.11,
                        "height_offset_m": 0.06,
                        "lateral_offset_m": 0.0,
                        "lift_m": 0.18,
                        "surface_bias_scale": 0.0,
                        "contact_retry": {"setback_delta_m": 0.02, "height_delta_m": -0.01},
                        "object_overrides": {
                            "apple": {"forward_offset_m": 0.095, "height_offset_m": 0.06},
                            "banana": {"forward_offset_m": 0.14, "height_offset_m": 0.06},
                            "orange": {"forward_offset_m": 0.105, "height_offset_m": 0.06},
                            "can": {"forward_offset_m": 0.115, "height_offset_m": 0.065},
                            "carton": {"forward_offset_m": 0.115, "height_offset_m": 0.065},
                        },
                    },
                    "place": {
                        "release_clearance_m": 0.025,
                        "lateral_adjustment_m": 0.0,
                        "carry_seconds": 3.0,
                    },
                },
            },
            {
                "name": "v2_cand_b_retry_bias_per_object",
                "program": {
                    "version": 2,
                    "pick": {
                        "forward_offset_m": 0.11,
                        "height_offset_m": 0.06,
                        "lateral_offset_m": 0.0,
                        "lift_m": 0.18,
                        "surface_bias_scale": 0.25,
                        "contact_retry": {"setback_delta_m": 0.02, "height_delta_m": -0.01},
                        "object_overrides": {
                            "apple": {"forward_offset_m": 0.105, "height_offset_m": 0.06},
                            "banana": {"forward_offset_m": 0.145, "height_offset_m": 0.06},
                            "orange": {"forward_offset_m": 0.11, "height_offset_m": 0.06},
                            "can": {"forward_offset_m": 0.12, "height_offset_m": 0.068},
                            "carton": {"forward_offset_m": 0.115, "height_offset_m": 0.065},
                        },
                    },
                    "place": {
                        "release_clearance_m": 0.025,
                        "lateral_adjustment_m": -0.008,
                        "carry_seconds": 3.0,
                    },
                },
            },
            {
                "name": "v2_cand_c_conservative_uniform_retry",
                "program": {
                    "version": 2,
                    "pick": {
                        "forward_offset_m": 0.115,
                        "height_offset_m": 0.06,
                        "lateral_offset_m": 0.0,
                        "lift_m": 0.18,
                        "contact_retry": {"setback_delta_m": 0.02, "height_delta_m": -0.01},
                    },
                    "place": {
                        "release_clearance_m": 0.027,
                        "lateral_adjustment_m": 0.0,
                        "carry_seconds": 3.2,
                    },
                },
            },
        ]
    return [
        {
            "name": "v3_cand_a_demo_guided_com_grasp_and_center_place",
            "program": {
                "version": 3,
                "pick": {
                    "forward_offset_m": 0.11,
                    "height_offset_m": 0.058,
                    "lateral_offset_m": 0.0,
                    "lift_m": 0.18,
                    "surface_bias_scale": 0.0,
                    "contact_retry": {"setback_delta_m": 0.02, "height_delta_m": -0.01},
                    "object_overrides": {
                        "apple": {"forward_offset_m": 0.095, "height_offset_m": 0.058},
                        "banana": {"forward_offset_m": 0.14, "height_offset_m": 0.058},
                        "orange": {"forward_offset_m": 0.108, "height_offset_m": 0.056},
                        "can": {"forward_offset_m": 0.115, "height_offset_m": 0.048},
                        "carton": {"forward_offset_m": 0.115, "height_offset_m": 0.062},
                    },
                },
                "place": {
                    "release_clearance_m": 0.025,
                    "lateral_adjustment_m": -0.008,
                    "forward_adjustment_m": 0.0,
                    "carry_seconds": 3.2,
                },
            },
        },
        {
            "name": "v3_cand_b_demo_guided_wider_retry_slower_carry",
            "program": {
                "version": 3,
                "pick": {
                    "forward_offset_m": 0.11,
                    "height_offset_m": 0.058,
                    "lateral_offset_m": 0.0,
                    "lift_m": 0.18,
                    "surface_bias_scale": 0.10,
                    "contact_retry": {"setback_delta_m": 0.022, "height_delta_m": -0.012},
                    "object_overrides": {
                        "apple": {"forward_offset_m": 0.098, "height_offset_m": 0.058},
                        "banana": {"forward_offset_m": 0.142, "height_offset_m": 0.058},
                        "orange": {"forward_offset_m": 0.11, "height_offset_m": 0.056},
                        "can": {"forward_offset_m": 0.118, "height_offset_m": 0.050},
                        "carton": {"forward_offset_m": 0.115, "height_offset_m": 0.064},
                    },
                },
                "place": {
                    "release_clearance_m": 0.025,
                    "lateral_adjustment_m": -0.010,
                    "forward_adjustment_m": 0.006,
                    "carry_seconds": 3.5,
                },
            },
        },
    ]


def choose_candidate(prompt, context, images, out_dir, alternatives, *, vision_snapshot=None, llm_config=None, bashrc=False):
    t0 = time.monotonic()
    if vision_snapshot is not None:
        from humanoid_skill_lab.exploration.local_vision import select

        chosen = select(vision_snapshot, prompt, context, images, out_dir, alternatives)
        backend = "local_qwen3_vl"
    else:
        payload = {
            **context,
            "prompt": prompt,
            "image_paths": [str(Path(p).resolve()) for p in images],
            "image_detail": "low",
            "alternatives": alternatives,
        }
        chosen = invoke_worker(
            "select", payload, llm_config, out_dir, bashrc=bashrc, inherit_credentials=not bashrc
        )["selected"]
        backend = "openai_api"
    return chosen, time.monotonic() - t0, backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True, choices=(1, 2))
    parser.add_argument("--prior-summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--vision-snapshot", type=Path)
    parser.add_argument("--llm-config", type=Path, default=ROOT / "humanoid_skill_lab/configs/llm.json")
    parser.add_argument("--bashrc", action="store_true")
    parser.add_argument("--demonstration", action="append", type=Path, default=[],
                        help="Advisory human/robot demonstration manifest(s) to condition exploration")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-proposals", type=int, default=2)
    args = parser.parse_args()

    from humanoid_skill_lab.exploration.demonstration import load_demonstration_manifest
    from humanoid_skill_lab.exploration.demo_harness import extract_demonstration_cues

    args.output.mkdir(parents=True, exist_ok=True)
    prior = json.loads(args.prior_summary.read_text())
    demos = [load_demonstration_manifest(path) for path in args.demonstration]
    demo_images = [d["image_paths"][0] for d in demos if d.get("image_paths")][:2]
    demo_cues = []
    cue_latency = 0.0
    for idx, demo in enumerate(demos):
        extracted = extract_demonstration_cues(
            demo,
            demo["task"],
            args.output / f"demo_cues_{idx:02d}",
            vision_snapshot=args.vision_snapshot,
            llm_config=args.llm_config,
            bashrc=args.bashrc,
        )
        demo_cues.append(extracted)
        cue_latency += extracted.get("latency_seconds", 0.0)
    cases = dev_cases()
    pool = candidate_pool(args.round)
    for item in pool:
        check_program(item["program"])

    started = time.monotonic()
    proposal_calls = 0
    proposal_latency = 0.0
    history = []
    best = None

    for attempt in range(min(args.max_proposals, len(pool))):
        context = {
            "round": args.round,
            "prior_version": prior["freeze"]["version"],
            "prior_aggregate": prior["aggregate"],
            "dev_history": [
                {"candidate": h["name"], "passed": h["passed"], "total": h["total"],
                 "gates": {r["id"]: r["first_failed_gate"] for r in h["trials"]}}
                for h in history
            ],
            "advisory_demonstrations": [
                {"kind": d["kind"], "source": d["source"], "task": d["task"], "usage": "advisory_only"}
                for d in demos
            ],
            "advisory_demo_cues": [c["cues"] for c in demo_cues],
            "goal": (
                "Maximize task success across curved banana pick, spherical apple pick-and-place, "
                "tall cylindrical can pick-and-place, and horizon-4 two-object ordered sorting while staying 100% safe."
            ),
        }
        prompt = (
            "Choose the strongest bounded tabletop manipulation skill program to fix the prior version's "
            "lift, carry, release, and multi-object horizon failures. Use the advisory human demonstration "
            "frames and extracted cues alongside real trial telemetry. Prioritize center-of-mass grasp height "
            "for tall cylinders, contact-guided grasp recovery, and centered low-clearance release."
        )
        chosen, latency, backend = choose_candidate(
            prompt, context, demo_images, args.output / f"proposal_{attempt:02d}", pool,
            vision_snapshot=args.vision_snapshot, llm_config=args.llm_config, bashrc=args.bashrc,
        )
        pool.remove(chosen)
        proposal_calls += 1
        proposal_latency += latency

        cand_dir = args.output / chosen["name"]
        prog_path = cand_dir / "program.json"
        save_json(prog_path, chosen["program"])
        rows = []
        for case in cases:
            row = run_case(
                case, prog_path, cand_dir / "trials",
                vision_snapshot=args.vision_snapshot, llm_config=args.llm_config,
                bashrc=args.bashrc, device=args.device,
            )
            rows.append(row)
            print(f"[dev R{args.round} {chosen['name']}] {row['id']}: success={row['success']} gate={row['first_failed_gate']} retries={row['retries']} wall={row['wall_seconds']:.1f}s", flush=True)
        passed = sum(1 for r in rows if r["success"])
        safe_all = all(r["safe"] and r["fall"] is False for r in rows)
        record = {
            "name": chosen["name"],
            "program": chosen["program"],
            "passed": passed,
            "total": len(rows),
            "safe_all": safe_all,
            "wall_seconds": sum(r["wall_seconds"] for r in rows),
            "simulated_seconds": sum(r["simulated_seconds"] for r in rows),
            "perception_calls": sum(r["perception_calls"] for r in rows),
            "perception_latency_seconds": sum(r["perception_latency_seconds"] for r in rows),
            "trials": rows,
        }
        history.append(record)
        if safe_all and (best is None or passed > best["passed"]):
            best = record
        if passed == len(rows) and safe_all:
            break

    exploration_record = {
        "round": args.round,
        "selected_name": best["name"] if best else None,
        "selected_program": best["program"] if best else None,
        "dev_passed": best["passed"] if best else 0,
        "dev_total": len(cases),
        "cost": {
            "proposal_calls": proposal_calls,
            "proposal_latency_seconds": proposal_latency,
            "demo_cue_extraction_seconds": cue_latency,
            "demonstrations_used": len(demos),
            "dev_episodes": sum(h["total"] for h in history),
            "dev_wall_seconds": time.monotonic() - started,
            "dev_simulated_seconds": sum(h["simulated_seconds"] for h in history),
            "dev_perception_calls": sum(h["perception_calls"] for h in history),
            "dev_perception_latency_seconds": sum(h["perception_latency_seconds"] for h in history),
        },
        "candidates_tested": history,
    }
    save_json(args.output / "exploration_summary.json", exploration_record)
    if best:
        save_json(args.output / "selected_program.json", best["program"])
    print(json.dumps({k: v for k, v in exploration_record.items() if k != "candidates_tested"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
