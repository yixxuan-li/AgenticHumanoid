"""Robot Skill Protocol v1.0 & v2.0: situation-robust packages and pluggable multi-skill adapters."""
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Protocol

from .protocol_adapters import (
    ADAPTER_REGISTRY,
    SkillAdapter,
    check_situation_envelope,
    composite_contract,
    dex3_contract,
    get_adapter,
    instantiate_template,
    navigation_contract,
    observe_onboard,
    register_adapter,
    validate_typed_inputs,
)
from .schema import ADAPTIVE_PRIMITIVES, load
from humanoid_skill_lab.types import Truth, BeliefState
from humanoid_skill_lab.provenance import canonical_hash


@dataclass
class Assessment:
    success: Truth
    measurements: dict = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)


@dataclass
class SkillResult:
    status: str
    reason: str
    measurements: dict = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)


class SkillContext(Protocol):
    """The host keeps evaluation state outside perception and control callbacks."""
    provider: object

    def now(self) -> float: ...  # monotonic simulation seconds
    def observe(self) -> BeliefState: ...
    def check(self, condition: str, belief: BeliefState) -> Truth: ...
    def cancelled(self) -> bool: ...
    def advance(self) -> None: ...  # one bounded tick, advancing now()
    def assess(self, criterion: str) -> Assessment: ...
    def stop(self) -> None: ...  # clear active motion; host-specific stable hold


def push_contract(program, manifest):
    """Export metadata for the existing fixed-binding tabletop benchmark (Protocol v1.0)."""
    references = {"object", "target"}
    first_capture = None
    for stage in program["stages"]:
        p = stage["parameters"]
        if stage["primitive"] == "snapshot":
            references.update(p["references"])
            if first_capture is None:
                first_capture = p["references"]
        if "reference" in p:
            references.add(p["reference"].removeprefix("snapshot_"))
        if "goal" in p:
            references.add(p["goal"])
        references.update(name.removeprefix("snapshot_") for name in p.get("direction_references", []))
    initial = first_capture or ["object", "target"]
    extended = any(
        s["primitive"] == "snapshot"
        or any(k in s["parameters"] for k in ["offset_frame", "direction_references", "max_pose_age"])
        or (s["primitive"] == "move_root_world" and "quaternion_wxyz" in s["parameters"])
        or s["parameters"].get("reference", "").startswith("snapshot_")
        or (
            "success_when" in s
            and s["success_when"] not in {"object_in_region(object,target)", "visible(object)", "hand_free(right)"}
        )
        for s in program["stages"]
    ) or bool(references - {"object", "target"})
    payload_version = (
        3
        if any(s["primitive"] in ADAPTIVE_PRIMITIVES for s in program["stages"])
        else (2 if extended or len(program["stages"]) > 16 or program["max_transitions"] > 32 else 1)
    )
    guarded_observation = False
    for stage in program["stages"]:
        if stage["primitive"] == "snapshot":
            break
        if stage["primitive"] == "observe" and stage.get("success_when", "").startswith("poses_available("):
            guarded_observation = True
    return {
        "protocol_version": "1.0",
        "name": program["name"],
        "skill_version": program["version"],
        "description": manifest.get("task", "Push the benchmark object into its target region, then retreat."),
        "implementation": {
            "kind": "stage_program",
            "path": "skill.json",
            "schema_version": payload_version,
            "sha256": canonical_hash(program),
        },
        "inputs": {name: {"type": "binding", "const": name} for name in sorted(references)},
        "coordinates": {
            "pose_frame": "world",
            "offset_frame": program.get("frame", "world"),
            "length": "m",
            "time": "s",
            "quaternion": "wxyz",
        },
        "requirements": [
            "MuJoCo",
            "ScaleBridge",
            "frozen ScaleBFM",
            "onboard RGB-D",
            manifest.get("perception_assumptions", "known 8cm cube and colored markers"),
            "right hand",
        ]
        + (["timestamped world-frame root position"] if payload_version == 3 else []),
        "preconditions": (
            ["robot_ready", "collision_free_start", "benchmark_setup_valid"]
            if guarded_observation
            else ["visible(object)", *[f"fresh_pose({name})" for name in initial], "benchmark_setup_valid"]
        ),
        "execution": {
            "entrypoint": "humanoid_skill_lab.skills.protocol:run",
            "timeout_s": float(manifest.get("episode_seconds", 22.0)),
        },
        "success_criterion": (
            "benchmark_ordered_push_and_retreat"
            if any(r.startswith("waypoint_") for r in references)
            else "benchmark_push_and_retreat"
        ),
        "observation_policy": {
            "initial_visibility_required": not guarded_observation,
            "fresh_pose_required_at_snapshot": True,
            "snapshot_is_current_visibility": False,
        },
        "declared_effects": ["object_in_region(object,target)"],
        "validation": {
            "status": manifest["status"],
            "scope": manifest.get("validation_scope", "Controlled tabletop benchmark; not the reconstructed room or real hardware"),
            "acquisition_type": manifest["acquisition_type"],
            "frozen_test": manifest.get("frozen_test"),
            "symbolic_rules_validated": manifest["symbolic_rules_validated"],
            "evidence": ["manifest.json", "evidence.json"],
        },
    }


def export_skill_package(directory, contract, program, *, extra_files=None):
    """Write and immediately re-verify a self-contained protocol skill package."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    impl_path = directory / contract["implementation"]["path"]
    impl_path.parent.mkdir(parents=True, exist_ok=True)
    impl_path.write_text(json.dumps(program, indent=2) + "\n")
    (directory / "skill.contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    if extra_files:
        for rel, content in extra_files.items():
            dest = (directory / rel).resolve()
            if not dest.is_relative_to(directory):
                raise ValueError("Extra package files must stay inside package directory")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, str):
                dest.write_text(content)
            else:
                dest.write_text(json.dumps(content, indent=2) + "\n")
    load_package(directory)
    return directory


def load_package(directory):
    directory = Path(directory).resolve()
    contract = json.loads((directory / "skill.contract.json").read_text())
    protocol_version = contract.get("protocol_version")
    if protocol_version not in {"1.0", "2.0"}:
        raise ValueError("Unsupported robot skill protocol version")
    impl = contract["implementation"]
    kind = impl["kind"]
    if protocol_version == "1.0" and kind != "stage_program":
        raise ValueError("This adapter supports stage_program only")
    adapter = get_adapter(kind)
    path = (directory / impl["path"]).resolve()
    if not path.is_relative_to(directory):
        raise ValueError("Implementation must remain within its package")
    raw_program = load(path) if kind == "stage_program" else json.loads(path.read_text())
    program = adapter.validate_payload(raw_program, contract)
    if canonical_hash(program) != impl["sha256"]:
        raise ValueError("Skill identity or digest mismatch; re-export after revision")
    if kind == "stage_program":
        if program["name"] != contract["name"] or program["version"] != contract["skill_version"]:
            raise ValueError("Skill identity or digest mismatch; re-export after revision")
    elif "version" in program and program["version"] != contract["skill_version"]:
        raise ValueError("Skill identity or digest mismatch; re-export after revision")
    timeout = contract["execution"]["timeout_s"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 240:
        raise ValueError("Invalid package timeout")
    return contract, program


def run(ctx: SkillContext, inputs: dict, *, package) -> SkillResult:
    """Execute any registered Protocol v1.0 or v2.0 skill package.

    Completion alone never establishes task success. Invalid packages/inputs raise
    before motion. Host exceptions propagate after stop().
    """
    contract, program = load_package(package)
    protocol_version = contract["protocol_version"]
    resolved_inputs = validate_typed_inputs(contract["inputs"], inputs, protocol_version=protocol_version)
    adapter = get_adapter(contract["implementation"]["kind"])
    contract_with_dir = {**contract, "_package_dir": str(Path(package).resolve())}

    def make_result(status, reason, assessment=None, events=None):
        a = assessment or Assessment(Truth.UNKNOWN)
        return SkillResult(status, reason, a.measurements, a.evidence, list(events or []))

    started = ctx.now()
    try:
        if not math.isfinite(started):
            raise ValueError("Host clock must be finite and monotonic")
        if ctx.cancelled():
            return make_result("cancelled", "host_cancelled")
        unavailable = adapter.unavailable_reason
        reason = unavailable(program) if callable(unavailable) else unavailable
        if reason is not None:
            return make_result("precondition_unmet", reason)
        belief = observe_onboard(ctx, started)
        in_envelope, env_reason = check_situation_envelope(contract, resolved_inputs, belief)
        if not in_envelope:
            return make_result("situation_out_of_envelope", env_reason)
        for raw_condition in contract["preconditions"]:
            condition = instantiate_template(raw_condition, resolved_inputs)
            value = ctx.check(condition, belief)
            if value != Truth.TRUE:
                return make_result("precondition_unmet", f"{condition}: {value}")
        return adapter.execute(ctx, contract_with_dir, program, resolved_inputs, make_result)
    finally:
        ctx.stop()


__all__ = [
    "ADAPTER_REGISTRY",
    "Assessment",
    "SkillAdapter",
    "SkillContext",
    "SkillResult",
    "composite_contract",
    "dex3_contract",
    "export_skill_package",
    "get_adapter",
    "load_package",
    "navigation_contract",
    "push_contract",
    "register_adapter",
    "run",
]
