"""OpenAI API planning and instruction grounding behind the deterministic symbolic verifier."""
import json
from pathlib import Path

from humanoid_skill_lab.exploration.gpt_client import GPTError
from humanoid_skill_lab.exploration.llm_worker import DEFAULT_LLM_CONFIG, invoke_worker
from humanoid_skill_lab.provenance import canonical_hash
from .tasks import screen_task


def validate_instruction_plan(raw, *, catalog, surfaces, skill_tasks):
    """Validate an OpenAI instruction-grounding plan against declared capabilities."""
    if not isinstance(raw, dict):
        raise ValueError("Planner output must be a JSON object")
    supported = raw.get("supported")
    if not isinstance(supported, bool):
        raise ValueError("Planner output must include boolean 'supported'")
    if not supported:
        reason = raw.get("reason") or raw.get("rationale") or "Requested instruction is outside validated capabilities"
        return {"supported": False, "reason": str(reason)}

    mode = raw.get("mode")
    rationale = str(raw.get("rationale") or "")
    if mode in {"tabletop_pick", "tabletop_place"}:
        obj = raw.get("object")
        surface = raw.get("surface")
        if isinstance(obj, str):
            obj = obj.strip().lower()
        if isinstance(surface, str):
            normalized_surface = surface.strip().lower()
            surface = surfaces.get(normalized_surface, normalized_surface)
        if obj not in catalog:
            raise ValueError(f"Planner selected unregistered object: {obj!r}")
        if surface not in set(surfaces.values()):
            raise ValueError(f"Planner selected unregistered surface: {surface!r}")
        result = {
            "supported": True,
            "mode": mode,
            "object": obj,
            "surface": surface,
            "rationale": rationale,
        }
        if mode == "tabletop_place":
            result["destination"] = str(raw.get("destination") or "tray").strip().lower()
        return result
    if mode == "tabletop_sort":
        objects = raw.get("objects")
        if (
            not isinstance(objects, list)
            or len(objects) != 2
            or any(not isinstance(item, str) or item.strip().lower() not in catalog for item in objects)
        ):
            raise ValueError(f"Planner selected invalid tabletop_sort objects: {objects!r}")
        normalized_objects = [item.strip().lower() for item in objects]
        if len(set(normalized_objects)) != 2:
            raise ValueError("tabletop_sort requires two distinct catalog objects")
        return {
            "supported": True,
            "mode": "tabletop_sort",
            "objects": normalized_objects,
            "surface": "office_desk",
            "rationale": rationale,
        }
    if mode == "skill_task":
        task = raw.get("task")
        if task not in skill_tasks:
            raise ValueError(f"Planner selected unsupported skill task: {task!r}")
        return {
            "supported": True,
            "mode": "skill_task",
            "task": task,
            "rationale": rationale,
        }
    raise ValueError(f"Unsupported planner mode: {mode!r}")


def plan_instruction(
    instruction,
    *,
    catalog,
    surfaces,
    skill_tasks,
    output,
    image=None,
    llm_config=None,
    bashrc=False,
    inherit_credentials=False,
    local_model=None,
):
    """Ground a natural-language user instruction via OpenAI API (default) or local Qwen3-VL."""
    config = llm_config or DEFAULT_LLM_CONFIG
    prompt = (
        "You are the high-level task planner for a Unitree G1 humanoid robot simulator. "
        "Map the user's natural-language instruction ONLY to a declared supported capability in the context. "
        "Never invent unregistered objects, surfaces, or skills. "
        "Return ONLY one JSON object with keys: supported (boolean), mode ('tabletop_pick' or 'skill_task' or null), "
        "object (catalog object name or null), surface (registered surface ID or null), "
        "task (skill task name or null), rationale (brief string), reason (brief refusal string when supported is false). "
        "If the user asks to pick/grasp/lift a catalog object from the desk/table, choose mode='tabletop_pick' "
        "with the exact catalog object name and surface='office_desk'. "
        "If the user asks for one of the declared skill tasks (e.g., push, turn, reach, face left/center/right, stand, change height), "
        "choose mode='skill_task' and the exact task key. "
        "If the instruction refers to an unknown object, an unverified action (such as opening a fridge or cooking), "
        "or is ambiguous/impossible, return supported=false with a clear reason."
    )
    images = [str(Path(image).resolve())] if image else []
    context = {
        "instruction": instruction,
        "tabletop_catalog": {
            name: {
                "profile": asset.profile,
                "dimensions_m": list(asset.dimensions),
                "mass_kg": asset.mass,
            }
            for name, asset in catalog.items()
        },
        "registered_surfaces": sorted(set(surfaces.values())),
        "surface_aliases": dict(surfaces),
        "skill_tasks": {name: list(aliases) for name, aliases in skill_tasks.items()},
    }
    if local_model is not None:
        from humanoid_skill_lab.exploration.local_vision import predict

        raw = predict(local_model, prompt, context, images, output)
        backend = "local_qwen3_vl"
    else:
        payload = {
            **context,
            "prompt": prompt,
            "image_paths": images,
            "image_detail": "high",
        }
        raw = invoke_worker(
            "plan",
            payload,
            config,
            output,
            bashrc=bashrc,
            inherit_credentials=inherit_credentials,
        )
        backend = "openai_api"
    validated = validate_instruction_plan(raw, catalog=catalog, surfaces=surfaces, skill_tasks=skill_tasks)
    validated["planner_backend"] = backend
    validated["plan_sha256"] = canonical_hash(validated)
    (Path(output) / "validated_plan.json").write_text(json.dumps(validated, indent=2) + "\n")
    return validated


def generate_symbolic_task(
    prompt,
    context,
    initial,
    operators,
    output,
    *,
    image=None,
    llm_config=None,
    bashrc=False,
    inherit_credentials=False,
    local_model=None,
    choices=None,
    normalize=None,
    validator=None,
):
    """Generate and symbolically screen a grounded task using OpenAI API (default) or local Qwen (ablation)."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    images = [str(Path(image).resolve())] if image else []
    task = None
    generation_method = "free_form"
    backend = "local_qwen3_vl" if local_model is not None else "openai_api"

    if local_model is not None:
        from humanoid_skill_lab.exploration.local_vision import predict, select

        try:
            task = predict(local_model, prompt, context, images, output / "free_form")
        except ValueError:
            task = None
        if task is not None and normalize is not None:
            try:
                task = normalize(task, output)
            except ValueError:
                task = None
        if (task is None or (validator is not None and not validator(task))) and choices:
            generation_method = "constrained_choice"
            task = select(
                local_model,
                "Choose a task for this scene that uses the validated operators and covers the requested goals.",
                context,
                images,
                output / "constrained",
                choices,
            )
    else:
        config = llm_config or DEFAULT_LLM_CONFIG
        try:
            task = invoke_worker(
                "plan",
                {**context, "prompt": prompt, "image_paths": images, "image_detail": "high"},
                config,
                output / "free_form",
                bashrc=bashrc,
                inherit_credentials=inherit_credentials,
            )
        except (ValueError, GPTError):
            task = None
        if task is not None and normalize is not None:
            try:
                task = normalize(task, output)
            except ValueError:
                task = None
        if (task is None or (validator is not None and not validator(task))) and choices:
            generation_method = "constrained_choice"
            selected = invoke_worker(
                "select",
                {
                    **context,
                    "prompt": (
                        "Choose a task for this scene that uses the validated operators "
                        "and covers the requested goals."
                    ),
                    "image_paths": images,
                    "image_detail": "low",
                    "alternatives": choices,
                },
                config,
                output / "constrained",
                bashrc=bashrc,
                inherit_credentials=inherit_credentials,
            )
            task = selected["selected"]

    if task is None:
        raise ValueError("Planner failed to produce a valid task specification")
    assessment = screen_task(task, initial, operators)
    return task, assessment, generation_method, backend
