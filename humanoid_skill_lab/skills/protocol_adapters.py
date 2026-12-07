"""Pluggable adapters and situation-robust contracts for Robot Skill Protocol v2.0."""
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable

from humanoid_skill_lab.provenance import canonical_hash
from humanoid_skill_lab.skills.dex3_transfer import check_program as check_dex3_program
from humanoid_skill_lab.skills.runtime import SkillRuntime
from humanoid_skill_lab.skills.schema import V3_PRIMITIVES, check as check_stage_program
from humanoid_skill_lab.types import Truth


@dataclass(frozen=True)
class SkillAdapter:
    """Adapter contract enabling arbitrary skill families under Robot Skill Protocol."""
    kind: str
    validate_payload: Callable[[dict, dict], dict]
    execute: Callable[[Any, dict, dict, dict, Callable], Any]


ADAPTER_REGISTRY: dict[str, SkillAdapter] = {}


def register_adapter(adapter: SkillAdapter) -> None:
    if not isinstance(adapter.kind, str) or not adapter.kind.strip():
        raise ValueError("Adapter kind must be a nonempty string")
    ADAPTER_REGISTRY[adapter.kind] = adapter


def get_adapter(kind: str) -> SkillAdapter:
    if kind not in ADAPTER_REGISTRY:
        raise ValueError(f"Unsupported skill implementation kind: {kind!r}")
    return ADAPTER_REGISTRY[kind]


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate_typed_inputs(expected: dict, provided: dict, *, protocol_version: str) -> dict:
    """Validate and resolve typed inputs, preserving strict v1.0 const semantics."""
    if protocol_version == "1.0":
        if set(provided) != set(expected) or any(provided[k] != v["const"] for k, v in expected.items()):
            raise ValueError("Expected the package's fixed object and target bindings")
        return dict(provided)

    unknown = set(provided) - set(expected)
    if unknown:
        raise ValueError(f"Unexpected skill inputs: {sorted(unknown)}")

    resolved = {}
    for key, spec in expected.items():
        if key not in provided:
            if "default" in spec:
                value = spec["default"]
            elif spec.get("required", True):
                raise ValueError(f"Missing required skill input: {key}")
            else:
                continue
        else:
            value = provided[key]

        kind = spec.get("type", "binding")
        if "const" in spec:
            if value != spec["const"]:
                raise ValueError(f"Expected fixed binding {spec['const']!r} for input {key!r}")
        elif kind in {"binding", "string"}:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Input {key!r} must be a nonempty string")
            if "enum" in spec and value not in spec["enum"]:
                raise ValueError(f"Input {key!r}={value!r} not in allowed values {spec['enum']}")
        elif kind == "string_list":
            if not isinstance(value, list) or not value or any(not isinstance(x, str) or not x.strip() for x in value):
                raise ValueError(f"Input {key!r} must be a nonempty list of strings")
            if "min_items" in spec and len(value) < spec["min_items"]:
                raise ValueError(f"Input {key!r} requires at least {spec['min_items']} items")
            if "max_items" in spec and len(value) > spec["max_items"]:
                raise ValueError(f"Input {key!r} allows at most {spec['max_items']} items")
            if "enum" in spec and any(x not in spec["enum"] for x in value):
                raise ValueError(f"Input {key!r} contains disallowed value")
        elif kind in {"pose_xy", "pose_xyz", "pose_se2"}:
            dims = 2 if kind == "pose_xy" else 3
            if not isinstance(value, (list, tuple)) or len(value) != dims or not all(_is_finite_number(x) for x in value):
                raise ValueError(f"Input {key!r} must be a finite {dims}-element numeric vector")
            bounds = spec.get("bounds")
            if bounds:
                for idx, axis in enumerate(("x", "y", "z" if kind == "pose_xyz" else "yaw")[:dims]):
                    if axis in bounds:
                        lo, hi = bounds[axis]
                        if not lo <= value[idx] <= hi:
                            raise ValueError(f"Input {key!r}.{axis}={value[idx]} outside [{lo}, {hi}]")
            value = [float(x) for x in value]
        elif kind == "number":
            if not _is_finite_number(value):
                raise ValueError(f"Input {key!r} must be a finite number")
            if "min" in spec and value < spec["min"]:
                raise ValueError(f"Input {key!r} below minimum {spec['min']}")
            if "max" in spec and value > spec["max"]:
                raise ValueError(f"Input {key!r} above maximum {spec['max']}")
            value = float(value)
        elif kind == "boolean":
            if type(value) is not bool:
                raise ValueError(f"Input {key!r} must be a boolean")
        elif kind == "finish_config":
            if not isinstance(value, dict) or not isinstance(value.get("mode"), str):
                raise ValueError(f"Input {key!r} must be a finish_config dict with string 'mode'")
            if "allowed_modes" in spec and value["mode"] not in spec["allowed_modes"]:
                raise ValueError(f"Finish mode {value['mode']!r} not in allowed modes {spec['allowed_modes']}")
        else:
            raise ValueError(f"Unsupported input type {kind!r} for {key!r}")
        resolved[key] = value
    return resolved


def instantiate_template(text: str, inputs: dict) -> str:
    """Substitute `{key}` placeholders in preconditions/criteria from resolved inputs."""
    result = text
    for key, value in inputs.items():
        token = "{" + key + "}"
        if token in result:
            if isinstance(value, dict) and "mode" in value:
                result = result.replace(token, str(value["mode"]))
            elif isinstance(value, list):
                result = result.replace(token, ",".join(str(x) for x in value))
            else:
                result = result.replace(token, str(value))
    return result


def check_situation_envelope(contract: dict, inputs: dict, belief) -> tuple[bool, str]:
    """Verify start pose, object pose, and finish configuration against the skill's operating envelope."""
    sit = contract.get("situation_contract")
    if not sit:
        return True, "no_envelope_constraints"

    finish = inputs.get("finish_config")
    allowed_finish = sit.get("supported_finish_modes")
    if finish is not None and allowed_finish is not None:
        if finish.get("mode") not in allowed_finish:
            return False, f"unsupported_finish_mode:{finish.get('mode')}"

    start_env = sit.get("start_pose_envelope")
    if start_env and "start_offset_se2" in inputs:
        dx, dy, dyaw = inputs["start_offset_se2"]
        max_xy = start_env.get("max_xy_offset_m")
        max_yaw = start_env.get("max_yaw_offset_rad")
        if max_xy is not None and math.hypot(dx, dy) > max_xy:
            return False, f"start_xy_offset_exceeded:{math.hypot(dx, dy):.3f}>{max_xy}"
        if max_yaw is not None and abs(dyaw) > max_yaw:
            return False, f"start_yaw_offset_exceeded:{abs(dyaw):.3f}>{max_yaw}"

    obj_env = sit.get("object_pose_envelope")
    if obj_env and "object_offset_xy" in inputs:
        ox, oy = inputs["object_offset_xy"]
        max_obj = obj_env.get("max_xy_offset_m")
        if max_obj is not None and math.hypot(ox, oy) > max_obj:
            return False, f"object_xy_offset_exceeded:{math.hypot(ox, oy):.3f}>{max_obj}"

    # Check live belief root/object distance envelope if belief supplies poses and contract bounds reach.
    max_reach = sit.get("max_object_reach_m")
    obj_key = inputs.get("object")
    if max_reach is not None and isinstance(obj_key, str) and hasattr(belief, "poses"):
        root_pose = belief.poses.get("robot_root")
        obj_pose = belief.poses.get(obj_key)
        if root_pose is not None and obj_pose is not None:
            dist = math.hypot(
                float(obj_pose.position[0]) - float(root_pose.position[0]),
                float(obj_pose.position[1]) - float(root_pose.position[1]),
            )
            if dist > max_reach:
                return False, f"object_beyond_reach:{dist:.3f}>{max_reach}"
    return True, "within_envelope"


def _assess_with_finish(ctx, criterion: str, inputs: dict):
    finish = inputs.get("finish_config")
    resolved_criterion = instantiate_template(criterion, inputs)
    if finish is not None:
        try:
            return ctx.assess(resolved_criterion, finish)
        except TypeError:
            return ctx.assess(resolved_criterion)
    return ctx.assess(resolved_criterion)


# ---------------------------------------------------------------------------
# Built-in Adapters
# ---------------------------------------------------------------------------

def _validate_stage_payload(program: dict, contract: dict) -> dict:
    impl = contract["implementation"]
    schema_version = impl.get("schema_version", 1)
    if type(schema_version) is not int or schema_version not in {1, 2, 3}:
        raise ValueError("Unsupported stage-program payload schema version")
    checked = check_stage_program(program)
    if any(stage["primitive"] in V3_PRIMITIVES for stage in checked["stages"]) and schema_version != 3:
        raise ValueError("This skill uses a primitive that requires payload schema version 3")
    return checked


def _execute_stage_program(ctx, contract: dict, program: dict, inputs: dict, make_result):
    runtime = SkillRuntime(program, ctx.provider)
    started = previous = ctx.now()
    while True:
        now = ctx.now()
        if not math.isfinite(now) or now < previous:
            raise ValueError("Host clock must be finite and monotonic")
        previous = now
        if ctx.cancelled():
            return make_result("cancelled", "host_cancelled", events=list(runtime.events))
        if now - started >= contract["execution"]["timeout_s"]:
            return make_result("timeout", "package_deadline", events=list(runtime.events))
        runtime.update(now, ctx.observe())
        if runtime.outcome == "completed":
            assessment = _assess_with_finish(ctx, contract["success_criterion"], inputs)
            return make_result(
                "success" if assessment.success == Truth.TRUE else "failure",
                "criterion_satisfied" if assessment.success == Truth.TRUE else "success_not_established",
                assessment=assessment,
                events=list(runtime.events),
            )
        if runtime.outcome != "running":
            return make_result(runtime.outcome, runtime.reason or runtime.outcome, events=list(runtime.events))
        ctx.advance()
        if ctx.now() <= now:
            raise ValueError("Host advance() must advance simulation time")


def _validate_navigation_payload(program: dict, contract: dict) -> dict:
    required = {"name", "version", "planner", "max_speed_m_s", "goal_tolerance_m", "clearance_radius_m"}
    if not isinstance(program, dict) or not required <= set(program):
        raise ValueError("Navigation skill payload missing required fields")
    if program["planner"] not in {"astar_grid", "waypoint_sequence", "camera_guided"}:
        raise ValueError(f"Unsupported navigation planner: {program['planner']!r}")
    if not _is_finite_number(program["max_speed_m_s"]) or not 0.04 <= program["max_speed_m_s"] <= 0.60:
        raise ValueError("Navigation max_speed_m_s must be in [0.04, 0.60]")
    if not _is_finite_number(program["goal_tolerance_m"]) or not 0.03 <= program["goal_tolerance_m"] <= 0.50:
        raise ValueError("Navigation goal_tolerance_m must be in [0.03, 0.50]")
    if not _is_finite_number(program["clearance_radius_m"]) or not 0.15 <= program["clearance_radius_m"] <= 0.80:
        raise ValueError("Navigation clearance_radius_m must be in [0.15, 0.80]")
    return program


def _execute_navigation_skill(ctx, contract: dict, program: dict, inputs: dict, make_result):
    started = previous = ctx.now()
    events = [{"event": "navigation_start", "time_s": started, "planner": program["planner"], "inputs": dict(inputs)}]
    if hasattr(ctx, "plan_navigation"):
        route = ctx.plan_navigation(inputs, program)
        if not route:
            events.append({"event": "route_blocked", "time_s": ctx.now()})
            return make_result("precondition_unmet", "navigation_route_blocked", events=events)
        events.append({"event": "route_planned", "time_s": ctx.now(), "waypoints": len(route)})
    else:
        route = [inputs.get("goal_xy", [0.0, 0.0])]

    if hasattr(ctx, "execute_navigation"):
        status = ctx.execute_navigation(route, program, inputs)
        now = ctx.now()
        if not math.isfinite(now) or now < previous:
            raise ValueError("Host clock must be finite and monotonic")
        events.append({"event": "navigation_exec", "time_s": now, "host_status": status})
        if ctx.cancelled():
            return make_result("cancelled", "host_cancelled", events=events)
        if now - started >= contract["execution"]["timeout_s"]:
            return make_result("timeout", "package_deadline", events=events)
        if status != "completed":
            return make_result("failure", str(status), events=events)
    else:
        # Tick-driven navigation host fallback (uses ctx.provider.set_navigation_goal or ctx.advance).
        goal_xy = route[-1]
        tol = float(inputs.get("finish_config", {}).get("tolerance_m", program["goal_tolerance_m"]))
        while True:
            now = ctx.now()
            if not math.isfinite(now) or now < previous:
                raise ValueError("Host clock must be finite and monotonic")
            previous = now
            if ctx.cancelled():
                return make_result("cancelled", "host_cancelled", events=events)
            if now - started >= contract["execution"]["timeout_s"]:
                return make_result("timeout", "package_deadline", events=events)
            belief = ctx.observe()
            root_pose = belief.poses.get("robot_root") if hasattr(belief, "poses") else None
            if root_pose is not None:
                dist = math.hypot(float(root_pose.position[0]) - goal_xy[0], float(root_pose.position[1]) - goal_xy[1])
                if dist <= tol:
                    events.append({"event": "goal_reached", "time_s": now, "error_m": dist})
                    break
            ctx.advance()
            if ctx.now() <= now:
                raise ValueError("Host advance() must advance simulation time")

    assessment = _assess_with_finish(ctx, contract["success_criterion"], inputs)
    return make_result(
        "success" if assessment.success == Truth.TRUE else "failure",
        "criterion_satisfied" if assessment.success == Truth.TRUE else "success_not_established",
        assessment=assessment,
        events=events,
    )


def _validate_dex3_payload(program: dict, contract: dict) -> dict:
    return check_dex3_program(program)


def _execute_dex3_manipulation_skill(ctx, contract: dict, program: dict, inputs: dict, make_result):
    started = previous = ctx.now()
    events = [{
        "event": "dex3_manipulation_start",
        "time_s": started,
        "version": program["version"],
        "inputs": dict(inputs),
    }]
    if not hasattr(ctx, "execute_dex3"):
        raise ValueError("Host context must implement execute_dex3(program, inputs) for dex3_manipulation_skill")

    outcome = ctx.execute_dex3(program, inputs)
    now = ctx.now()
    if not math.isfinite(now) or now < previous:
        raise ValueError("Host clock must be finite and monotonic")
    events.append({"event": "dex3_manipulation_end", "time_s": now, "outcome": outcome})
    if ctx.cancelled():
        return make_result("cancelled", "host_cancelled", events=events)
    if now - started >= contract["execution"]["timeout_s"]:
        return make_result("timeout", "package_deadline", events=events)
    if outcome not in {True, "completed", "success"}:
        assessment = _assess_with_finish(ctx, contract["success_criterion"], inputs)
        return make_result("failure", str(outcome), assessment=assessment, events=events)

    assessment = _assess_with_finish(ctx, contract["success_criterion"], inputs)
    return make_result(
        "success" if assessment.success == Truth.TRUE else "failure",
        "criterion_satisfied" if assessment.success == Truth.TRUE else "success_not_established",
        assessment=assessment,
        events=events,
    )


def _validate_composite_payload(program: dict, contract: dict) -> dict:
    if not isinstance(program, dict) or not isinstance(program.get("steps"), list) or not program["steps"]:
        raise ValueError("Composite skill payload requires a nonempty 'steps' list")
    for idx, step in enumerate(program["steps"]):
        if not isinstance(step, dict) or not isinstance(step.get("package"), str) or not isinstance(step.get("input_map"), dict):
            raise ValueError(f"Composite step {idx} requires 'package' and 'input_map'")
    return program


def _execute_composite_skill(ctx, contract: dict, program: dict, inputs: dict, make_result):
    from humanoid_skill_lab.skills.protocol import run as run_protocol_skill

    started = ctx.now()
    events = [{"event": "composite_start", "time_s": started, "steps": len(program["steps"])}]
    base_dir = Path(contract["_package_dir"])
    for idx, step in enumerate(program["steps"]):
        if ctx.cancelled():
            return make_result("cancelled", "host_cancelled", events=events)
        if ctx.now() - started >= contract["execution"]["timeout_s"]:
            return make_result("timeout", "package_deadline", events=events)
        child_pkg = (base_dir / step["package"]).resolve()
        child_inputs = {}
        for child_key, expr in step["input_map"].items():
            if isinstance(expr, str) and expr.startswith("$"):
                ref = expr[1:]
                if ref not in inputs:
                    raise ValueError(f"Composite step {idx} references missing input {ref!r}")
                child_inputs[child_key] = inputs[ref]
            else:
                child_inputs[child_key] = expr
        child_result = run_protocol_skill(ctx, child_inputs, package=child_pkg)
        events.append({
            "event": "composite_step",
            "step": idx,
            "package": step["package"],
            "status": child_result.status,
            "reason": child_result.reason,
        })
        if child_result.status != "success":
            return make_result(
                child_result.status,
                f"step_{idx}_failed:{child_result.reason}",
                events=events,
            )

    assessment = _assess_with_finish(ctx, contract["success_criterion"], inputs)
    return make_result(
        "success" if assessment.success == Truth.TRUE else "failure",
        "criterion_satisfied" if assessment.success == Truth.TRUE else "success_not_established",
        assessment=assessment,
        events=events,
    )


def _validate_wholebody_mobile_payload(program: dict, contract: dict) -> dict:
    required = {"name", "version", "task_kind", "min_travel_m", "walk_speed_m_s"}
    if not isinstance(program, dict) or not required <= set(program):
        raise ValueError("Whole-body mobile skill payload missing required fields")
    if program["task_kind"] not in {"ground_pick_5m", "bimanual_carry_5m", "bimanual_handoff_5m"}:
        raise ValueError(f"Unsupported wholebody_mobile task_kind: {program['task_kind']!r}")
    if not _is_finite_number(program["min_travel_m"]) or program["min_travel_m"] < 5.0:
        raise ValueError("Whole-body mobile skill requires min_travel_m >= 5.0")
    if not _is_finite_number(program["walk_speed_m_s"]) or not 0.10 <= program["walk_speed_m_s"] <= 0.60:
        raise ValueError("Whole-body mobile walk_speed_m_s must be in [0.10, 0.60]")
    return program


def _execute_wholebody_mobile_skill(ctx, contract: dict, program: dict, inputs: dict, make_result):
    started = ctx.now()
    events = [
        {
            "event": "wholebody_mobile_start",
            "time_s": started,
            "task_kind": program["task_kind"],
            "inputs": dict(inputs),
        }
    ]
    if not hasattr(ctx, "execute_wholebody_mobile"):
        return make_result("failure", "host_missing_wholebody_mobile_executor", events=events)
    outcome = ctx.execute_wholebody_mobile(program, inputs)
    events.append({"event": "wholebody_mobile_end", "time_s": ctx.now(), "outcome": outcome})
    if outcome != "completed":
        return make_result("failure", str(outcome), events=events)
    assessment = _assess_with_finish(ctx, contract["success_criterion"], inputs)
    return make_result(
        "success" if assessment.success == Truth.TRUE else "failure",
        "criterion_satisfied" if assessment.success == Truth.TRUE else "success_not_established",
        assessment=assessment,
        events=events,
    )


def register_builtin_adapters() -> None:
    register_adapter(SkillAdapter("stage_program", _validate_stage_payload, _execute_stage_program))
    register_adapter(SkillAdapter("navigation_skill", _validate_navigation_payload, _execute_navigation_skill))
    register_adapter(SkillAdapter("dex3_manipulation_skill", _validate_dex3_payload, _execute_dex3_manipulation_skill))
    register_adapter(SkillAdapter("composite_skill", _validate_composite_payload, _execute_composite_skill))
    register_adapter(SkillAdapter("wholebody_mobile_skill", _validate_wholebody_mobile_payload, _execute_wholebody_mobile_skill))


register_builtin_adapters()


# ---------------------------------------------------------------------------
# Protocol v2.0 Contract Builders (Navigation, Dex3 Manipulation, Composite)
# ---------------------------------------------------------------------------

def navigation_contract(program: dict, *, name: str, description: str, validation: dict, timeout_s: float = 45.0) -> dict:
    checked = _validate_navigation_payload(program, {})
    return {
        "protocol_version": "2.0",
        "name": name,
        "skill_version": int(checked["version"]),
        "description": description,
        "implementation": {
            "kind": "navigation_skill",
            "path": "skill.json",
            "schema_version": 1,
            "sha256": canonical_hash(checked),
        },
        "inputs": {
            "goal_xy": {"type": "pose_xy", "bounds": {"x": [-15.0, 25.0], "y": [-15.0, 25.0]}},
            "start_offset_se2": {"type": "pose_se2", "required": False, "default": [0.0, 0.0, 0.0]},
            "finish_config": {
                "type": "finish_config",
                "allowed_modes": ["reach_goal", "reach_and_orient"],
                "default": {"mode": "reach_goal", "tolerance_m": checked["goal_tolerance_m"], "hold_s": 1.0},
            },
        },
        "coordinates": {"pose_frame": "world", "offset_frame": "episode", "length": "m", "time": "s", "quaternion": "wxyz"},
        "situation_contract": {
            "reference_frame": "world",
            "start_pose_envelope": {"max_xy_offset_m": 2.0, "max_yaw_offset_rad": 3.1416},
            "supported_finish_modes": ["reach_goal", "reach_and_orient"],
            "recovery_policy": "replan_route",
        },
        "requirements": ["MuJoCo", "frozen ScaleBFM", "collision_map_or_odometry"],
        "preconditions": ["robot_ready", "collision_free_start"],
        "execution": {"entrypoint": "humanoid_skill_lab.skills.protocol:run", "timeout_s": float(timeout_s)},
        "success_criterion": "navigation_{finish_config}",
        "declared_effects": ["robot_at(goal)"],
        "validation": validation,
    }


def dex3_contract(
    program: dict,
    *,
    name: str,
    description: str,
    validation: dict,
    allowed_objects: list[str],
    allowed_destinations: list[str],
    demonstration_provenance: list[dict] | None = None,
    timeout_s: float = 90.0,
) -> dict:
    checked = check_dex3_program(program)
    return {
        "protocol_version": "2.0",
        "name": name,
        "skill_version": int(checked["version"]),
        "description": description,
        "implementation": {
            "kind": "dex3_manipulation_skill",
            "path": "skill.json",
            "schema_version": 1,
            "sha256": canonical_hash(checked),
        },
        "inputs": {
            "object": {"type": "binding", "enum": list(allowed_objects)},
            "destination": {"type": "binding", "enum": list(allowed_destinations), "default": allowed_destinations[0]},
            "start_offset_se2": {"type": "pose_se2", "required": False, "default": [0.0, 0.0, 0.0]},
            "object_offset_xy": {"type": "pose_xy", "required": False, "default": [0.0, 0.0]},
            "finish_config": {
                "type": "finish_config",
                "allowed_modes": ["hold", "place_in_region", "ordered_sort"],
                "default": {"mode": "place_in_region", "radius_m": 0.045, "settle_s": 0.75},
            },
        },
        "coordinates": {"pose_frame": "world", "offset_frame": "workcell", "length": "m", "time": "s", "quaternion": "wxyz"},
        "situation_contract": {
            "reference_frame": "workcell",
            "start_pose_envelope": {"max_xy_offset_m": 0.12, "max_yaw_offset_rad": 0.25},
            "object_pose_envelope": {"max_xy_offset_m": 0.10},
            "max_object_reach_m": 0.85,
            "supported_finish_modes": ["hold", "place_in_region", "ordered_sort"],
            "recovery_policy": "contact_retry" if checked.get("pick", {}).get("contact_retry") else "none",
        },
        "requirements": ["MuJoCo Warp 4.0.1", "frozen ScaleBFM", "Dex3 right hand", "head RGB-D VLM grounding"],
        "preconditions": ["robot_ready", "collision_free_start", "visible({object})"],
        "execution": {"entrypoint": "humanoid_skill_lab.skills.protocol:run", "timeout_s": float(timeout_s)},
        "success_criterion": "dex3_{finish_config}",
        "declared_effects": ["object_in_region({object},{destination})", "hand_free(right)"],
        "demonstration_provenance": demonstration_provenance or [],
        "validation": validation,
    }


def composite_contract(
    program: dict,
    *,
    name: str,
    version: int,
    description: str,
    inputs: dict,
    validation: dict,
    timeout_s: float = 150.0,
) -> dict:
    checked = _validate_composite_payload(program, {})
    return {
        "protocol_version": "2.0",
        "name": name,
        "skill_version": int(version),
        "description": description,
        "implementation": {
            "kind": "composite_skill",
            "path": "skill.json",
            "schema_version": 1,
            "sha256": canonical_hash(checked),
        },
        "inputs": inputs,
        "coordinates": {"pose_frame": "world", "offset_frame": "world", "length": "m", "time": "s", "quaternion": "wxyz"},
        "situation_contract": {
            "reference_frame": "world",
            "supported_finish_modes": ["place_in_region", "hold", "reach_goal"],
            "recovery_policy": "step_level_recovery",
        },
        "requirements": ["MuJoCo", "frozen ScaleBFM", "registered child skill packages"],
        "preconditions": ["robot_ready", "collision_free_start"],
        "execution": {"entrypoint": "humanoid_skill_lab.skills.protocol:run", "timeout_s": float(timeout_s)},
        "success_criterion": "composite_task_complete",
        "declared_effects": ["composite_goal_satisfied"],
        "validation": validation,
    }


def wholebody_mobile_contract(
    program: dict,
    *,
    name: str,
    description: str,
    validation: dict,
    allowed_scenes: tuple[str, ...] = ("coastal", "urban"),
    timeout_s: float = 120.0,
) -> dict:
    checked = _validate_wholebody_mobile_payload(program, {})
    return {
        "protocol_version": "2.0",
        "name": name,
        "skill_version": int(checked["version"]),
        "description": description,
        "implementation": {
            "kind": "wholebody_mobile_skill",
            "path": "skill.json",
            "schema_version": 1,
            "sha256": canonical_hash(checked),
        },
        "inputs": {
            "scene": {"type": "string", "enum": list(allowed_scenes), "default": allowed_scenes[0]},
            "finish_config": {
                "type": "finish_config",
                "allowed_modes": ["deliver_5m", "handoff_and_place_5m"],
                "default": {"mode": "deliver_5m", "min_travel_m": float(checked["min_travel_m"])},
            },
        },
        "coordinates": {"pose_frame": "world", "offset_frame": "world", "length": "m", "time": "s", "quaternion": "wxyz"},
        "situation_contract": {
            "reference_frame": "world",
            "supported_finish_modes": ["deliver_5m", "handoff_and_place_5m"],
            "recovery_policy": "integral_wholebody_servo",
        },
        "requirements": ["MuJoCo", "frozen ScaleBFM VR-3", "Unitree G1 29-DOF + dual Dex3-1 hands", "collision-free >=5m corridor"],
        "preconditions": ["robot_ready", "collision_free_corridor_ge_5m({scene})"],
        "execution": {"entrypoint": "humanoid_skill_lab.skills.protocol:run", "timeout_s": float(timeout_s)},
        "success_criterion": "wholebody_mobile_{finish_config}",
        "declared_effects": ["robot_traveled_ge_5m", f"completed({checked['task_kind']})"],
        "validation": validation,
    }
