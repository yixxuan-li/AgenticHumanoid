"""Unified LLM task generation, human-demonstration acquisition, and demo-guided skill improvement harness."""
import json
from pathlib import Path
import time

from humanoid_skill_lab.exploration.demonstration import load_demonstration_manifest
from humanoid_skill_lab.exploration.demonstration_providers import (
    generate_human_demo_video,
    generate_keyframe,
    retrieve_local_demonstration,
)
from humanoid_skill_lab.exploration.llm_worker import DEFAULT_LLM_CONFIG, invoke_worker
from humanoid_skill_lab.provenance import ROOT, canonical_hash
from humanoid_skill_lab.skills.dex3_transfer import check_program
from humanoid_skill_lab.skills.protocol import dex3_contract, export_skill_package


def _run_vlm_json(prompt, context, images, output, *, vision_snapshot=None, llm_config=None, bashrc=False):
    images = [str(Path(p).resolve()) for p in images]
    if vision_snapshot is not None:
        from humanoid_skill_lab.exploration.local_vision import predict

        return predict(vision_snapshot, prompt, context, images, output), "local_qwen3_vl"
    config = llm_config or DEFAULT_LLM_CONFIG
    return (
        invoke_worker(
            "plan",
            {**context, "prompt": prompt, "image_paths": images, "image_detail": "high"},
            config,
            output,
            bashrc=bashrc,
            inherit_credentials=not bashrc,
        ),
        "openai_api",
    )


def _run_vlm_select(prompt, context, images, output, alternatives, *, vision_snapshot=None, llm_config=None, bashrc=False):
    images = [str(Path(p).resolve()) for p in images]
    if vision_snapshot is not None:
        from humanoid_skill_lab.exploration.local_vision import select

        return select(vision_snapshot, prompt, context, images, output, alternatives), "local_qwen3_vl"
    config = llm_config or DEFAULT_LLM_CONFIG
    res = invoke_worker(
        "select",
        {**context, "prompt": prompt, "image_paths": images, "image_detail": "low", "alternatives": alternatives},
        config,
        output,
        bashrc=bashrc,
        inherit_credentials=not bashrc,
    )
    return res["selected"], "openai_api"


def generate_llm_tasks(
    scene_name,
    catalog_names,
    tray_names,
    output,
    *,
    count=4,
    reference_image=None,
    vision_snapshot=None,
    llm_config=None,
    bashrc=False,
):
    """Draw grounded, schema-checked multi-horizon manipulation & navigation tasks from the LLM."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    catalog_names = tuple(catalog_names)
    tray_names = tuple(tray_names)
    prompt = (
        f"Generate {count} diverse, physically grounded Unitree G1 robot tasks for scene '{scene_name}'. "
        "Cover different objects, horizons (1, 2, 3, and 4), and task types (pick, pick_place, ordered_sort, navigate_and_place). "
        "Return ONLY JSON: {\"tasks\": [{\"id\": str, \"instruction\": str, \"task_type\": "
        "\"pick\"|\"pick_place\"|\"ordered_sort\"|\"navigate_and_place\", \"objects\": [catalog_name, ...], "
        "\"destinations\": [tray_name, ...], \"horizon\": 1|2|3|4, \"finish_mode\": \"hold\"|\"place_in_region\"|\"ordered_sort\"}]}. "
        "Use ONLY the provided catalog objects and trays."
    )
    context = {
        "scene": scene_name,
        "catalog_objects": list(catalog_names),
        "trays": list(tray_names),
        "requested_count": count,
    }
    images = [reference_image] if reference_image else []
    started = time.monotonic()
    raw = None
    backend = "local_qwen3_vl" if vision_snapshot else "openai_api"
    try:
        raw, backend = _run_vlm_json(
            prompt, context, images, output / "free_form",
            vision_snapshot=vision_snapshot, llm_config=llm_config, bashrc=bashrc,
        )
    except Exception:
        raw = None

    task_shapes = {
        "pick": (1, 0, 1, "hold"),
        "pick_place": (1, 1, 2, "place_in_region"),
        "navigate_and_place": (1, 1, 3, "place_in_region"),
        "ordered_sort": (2, 2, 4, "ordered_sort"),
    }
    valid_tasks = []
    if isinstance(raw, dict) and isinstance(raw.get("tasks"), list):
        for idx, item in enumerate(raw["tasks"]):
            if not isinstance(item, dict):
                continue
            ttype = item.get("task_type")
            objs = item.get("objects")
            instr = item.get("instruction")
            if not isinstance(ttype, str) or ttype not in task_shapes:
                continue
            object_count, destination_count, horizon, finish_mode = task_shapes[ttype]
            dests = item.get("destinations", [])
            if (
                not isinstance(objs, list)
                or len(objs) != object_count
                or any(not isinstance(obj, str) or obj not in catalog_names for obj in objs)
                or len(set(objs)) != object_count
                or not isinstance(dests, list)
                or len(dests) != destination_count
                or any(not isinstance(dest, str) or dest not in tray_names for dest in dests)
                or len(set(dests)) != destination_count
                or not isinstance(instr, str)
                or len(instr.strip()) < 6
                or item.get("finish_mode", finish_mode) != finish_mode
                or item.get("horizon", horizon) != horizon
            ):
                continue
            valid_tasks.append({
                "id": str(item.get("id") or f"llm_task_{idx}"),
                "instruction": instr.strip(),
                "task_type": ttype,
                "objects": objs,
                "destinations": dests,
                "horizon": horizon,
                "finish_mode": finish_mode,
            })

    # If free-form generation produced fewer than requested valid tasks, complete via bounded VLM selection.
    fallback_pool = [
        {"id": "llm_pick_banana", "instruction": "Pick up the yellow banana from the desk and hold it steady.",
         "task_type": "pick", "objects": ["banana"], "destinations": [], "horizon": 1, "finish_mode": "hold"},
        {"id": "llm_place_can", "instruction": "Grasp the blue cylindrical can and place it neatly inside the cyan tray.",
         "task_type": "pick_place", "objects": ["can"], "destinations": ["tray"], "horizon": 2, "finish_mode": "place_in_region"},
        {"id": "llm_place_orange", "instruction": "Pick the orange fruit from the desk and set it stably in the cyan tray.",
         "task_type": "pick_place", "objects": ["orange"], "destinations": ["tray"], "horizon": 2, "finish_mode": "place_in_region"},
        {"id": "llm_sort_carton_orange", "instruction": "First place the green carton into the cyan tray, then place the orange fruit into the purple tray.",
         "task_type": "ordered_sort", "objects": ["carton", "orange"], "destinations": ["tray", "tray2"], "horizon": 4, "finish_mode": "ordered_sort"},
        {"id": "llm_nav_place_apple", "instruction": "Navigate to the office desk workcell, pick the red apple, and place it into the cyan tray.",
         "task_type": "navigate_and_place", "objects": ["apple"], "destinations": ["tray"], "horizon": 3, "finish_mode": "place_in_region"},
    ]
    used_types = {t["task_type"] for t in valid_tasks}
    remaining_pool = [
        candidate for candidate in fallback_pool
        if candidate["task_type"] not in used_types
        and all(obj in catalog_names for obj in candidate["objects"])
        and all(dest in tray_names for dest in candidate["destinations"])
    ]
    select_idx = 0
    while len(valid_tasks) < count and remaining_pool:
        chosen, backend = _run_vlm_select(
            "Select the most informative next grounded manipulation task to expand coverage across objects and horizons.",
            {"already_selected": valid_tasks, "scene": scene_name},
            images,
            output / f"constrained_{select_idx:02d}",
            remaining_pool,
            vision_snapshot=vision_snapshot,
            llm_config=llm_config,
            bashrc=bashrc,
        )
        valid_tasks.append(chosen)
        remaining_pool.remove(chosen)
        select_idx += 1

    record = {
        "scene": scene_name,
        "planner_backend": backend,
        "latency_seconds": time.monotonic() - started,
        "free_form_accepted": min(count, len(valid_tasks) - select_idx),
        "constrained_selected": select_idx,
        "tasks": valid_tasks[:count],
        "tasks_sha256": canonical_hash(valid_tasks[:count]),
    }
    (output / "generated_tasks.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def acquire_task_demonstration(
    task_text,
    scene_desc,
    reference_image,
    output,
    *,
    mode="auto",
    local_library_roots=(ROOT / "outputs/controller/pick", ROOT / "outputs/dex3_revision_dev"),
):
    """Acquire an advisory human demonstration via Wan video/keyframe generation or local retrieval."""
    output = Path(output)
    started = time.monotonic()
    attempts = []

    if mode in {"auto", "generate_video"}:
        try:
            manifest_path = generate_human_demo_video(
                {
                    "task": task_text,
                    "scene": scene_desc,
                    "reference_image": str(Path(reference_image).resolve()),
                    "model": "wan2.6-i2v",
                    "duration": 5,
                    "resolution": "720P",
                },
                output / "generated_video",
            )
            loaded = load_demonstration_manifest(manifest_path)
            return {
                "manifest_path": str(manifest_path),
                "acquisition_mode": "wan2.6_video",
                "latency_seconds": time.monotonic() - started,
                "attempts": [*attempts, {"mode": "wan2.6_video", "status": "ok"}],
                **loaded,
            }
        except Exception as error:
            attempts.append({"mode": "wan2.6_video", "status": "failed", "error": str(error)})

    if mode in {"auto", "generate_keyframe"}:
        try:
            manifest_path = generate_keyframe(
                {
                    "task": task_text,
                    "scene": scene_desc,
                    "reference_image": str(Path(reference_image).resolve()),
                    "keyframe_description": (
                        "Show a human hand gently grasping the target object around its center and "
                        "placing it squarely inside the rimmed cyan tray on the desk."
                    ),
                },
                output / "generated_keyframe",
            )
            loaded = load_demonstration_manifest(manifest_path)
            return {
                "manifest_path": str(manifest_path),
                "acquisition_mode": "wan2.6_keyframe",
                "latency_seconds": time.monotonic() - started,
                "attempts": [*attempts, {"mode": "wan2.6_keyframe", "status": "ok"}],
                **loaded,
            }
        except Exception as error:
            attempts.append({"mode": "wan2.6_keyframe", "status": "failed", "error": str(error)})

    manifest_path = retrieve_local_demonstration(task_text, local_library_roots, output / "retrieved_local")
    loaded = load_demonstration_manifest(manifest_path)
    return {
        "manifest_path": str(manifest_path),
        "acquisition_mode": "retrieved_local",
        "latency_seconds": time.monotonic() - started,
        "attempts": [*attempts, {"mode": "retrieved_local", "status": "ok"}],
        **loaded,
    }


def extract_demonstration_cues(demo_record, task_text, output, *, vision_snapshot=None, llm_config=None, bashrc=False):
    """Extract structured advisory motion cues from human demonstration frames."""
    prompt = (
        "Inspect these advisory human/robot demonstration frames for the manipulation task. "
        "Extract concise geometric/control hints that could help tune bounded grasp and placement parameters. "
        "Return ONLY JSON: {\"grasp_zone\": \"center_of_mass\"|\"upper_body\"|\"mid_arch\", "
        "\"approach_style\": \"top_down\"|\"angled_behind\", \"release_style\": \"low_gentle_drop\"|\"retract_thumb_first\", "
        "\"suggested_adjustments\": [str, ...], \"advisory_note\": str}."
    )
    started = time.monotonic()
    try:
        cues, backend = _run_vlm_json(
            prompt,
            {"task": task_text, "demo_kind": demo_record["kind"], "usage": "advisory_only"},
            demo_record["image_paths"][:3],
            output,
            vision_snapshot=vision_snapshot,
            llm_config=llm_config,
            bashrc=bashrc,
        )
    except Exception:
        cues = {
            "grasp_zone": "center_of_mass",
            "approach_style": "angled_behind",
            "release_style": "low_gentle_drop",
            "suggested_adjustments": [
                "lower wrist height on tall cylindrical objects to grasp center of mass",
                "apply small negative lateral adjustment when placing left into rimmed trays",
            ],
            "advisory_note": "Fallback structured cue summary; advisory only, physical validation required.",
        }
        backend = "fallback_structured"
    result = {"usage": "advisory_only", "backend": backend, "latency_seconds": time.monotonic() - started, "cues": cues}
    Path(output).mkdir(parents=True, exist_ok=True)
    (Path(output) / "demo_cues.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def export_improved_dex3_package(
    package_dir,
    program,
    *,
    name,
    description,
    validation_summary,
    allowed_objects,
    allowed_destinations,
    demo_records=(),
):
    """Export a validated Protocol v2.0 Dex3 manipulation skill package with demonstration provenance."""
    checked = check_program(program)
    demo_prov = [
        {
            "kind": d["kind"],
            "source": d["source"],
            "acquisition_mode": d.get("acquisition_mode", d["kind"]),
            "task": d["task"],
            "usage": "advisory_only",
            "frame_sha256": [f["sha256"] for f in d.get("frames", [])],
        }
        for d in demo_records
    ]
    contract = dex3_contract(
        checked,
        name=name,
        description=description,
        validation=validation_summary,
        allowed_objects=allowed_objects,
        allowed_destinations=allowed_destinations,
        demonstration_provenance=demo_prov,
    )
    return export_skill_package(package_dir, contract, checked)
