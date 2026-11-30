"""Robot Skill Protocol v1: packages and a host-driven stage-program adapter."""
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Protocol

from .runtime import SkillRuntime
from .schema import ADAPTIVE_PRIMITIVES, V3_PRIMITIVES, load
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
    """The host owns physics, perception, bindings, assessment and stop behavior."""
    provider: object

    def now(self) -> float: ...  # monotonic simulation seconds
    def observe(self) -> BeliefState: ...
    def check(self, condition: str, belief: BeliefState) -> Truth: ...
    def cancelled(self) -> bool: ...
    def advance(self) -> None: ...  # one bounded tick, advancing now()
    def assess(self, criterion: str) -> Assessment: ...
    def stop(self) -> None: ...  # clear active motion; host-specific stable hold


def push_contract(program, manifest):
    """Export metadata for the existing fixed-binding tabletop benchmark only."""
    references={"object","target"}
    first_capture=None
    for stage in program["stages"]:
        p=stage["parameters"]
        if stage["primitive"]=="snapshot":
            references.update(p["references"])
            if first_capture is None:first_capture=p["references"]
        if "reference" in p:references.add(p["reference"].removeprefix("snapshot_"))
        if "goal" in p:references.add(p["goal"])
        references.update(name.removeprefix("snapshot_") for name in p.get("direction_references",[]))
    initial=first_capture or ["object","target"]
    extended=any(s['primitive']=='snapshot' or any(k in s['parameters'] for k in ['offset_frame','direction_references','max_pose_age'])
                 or (s['primitive']=='move_root_world' and 'quaternion_wxyz' in s['parameters'])
                 or s['parameters'].get('reference','').startswith('snapshot_')
                 or ('success_when' in s and s['success_when'] not in {'object_in_region(object,target)','visible(object)','hand_free(right)'})
                 for s in program['stages']) or bool(references-{'object','target'})
    payload_version=3 if any(s["primitive"] in ADAPTIVE_PRIMITIVES for s in program["stages"]) else (
        2 if extended or len(program['stages'])>16 or program['max_transitions']>32 else 1)
    guarded_observation=False
    for stage in program["stages"]:
        if stage["primitive"]=="snapshot":break
        if stage["primitive"]=="observe" and stage.get("success_when","").startswith("poses_available("):
            guarded_observation=True
    return {
        "protocol_version": "1.0", "name": program["name"],
        "skill_version": program["version"],
        "description": manifest.get("task", "Push the benchmark object into its target region, then retreat."),
        "implementation": {"kind": "stage_program", "path": "skill.json",
                           "schema_version":payload_version,
                           "sha256": canonical_hash(program)},
        "inputs": {name:{"type":"binding","const":name} for name in sorted(references)},
        "coordinates": {"pose_frame": "world", "offset_frame": program.get("frame", "world"),
                        "length": "m", "time": "s", "quaternion": "wxyz"},
        "requirements": ["MuJoCo", "ScaleBridge", "frozen ScaleBFM", "onboard RGB-D",
                         manifest.get("perception_assumptions","known 8cm cube and colored markers"), "right hand"]
                        + (["timestamped world-frame root position"] if payload_version == 3 else []),
        "preconditions": (["robot_ready","collision_free_start","benchmark_setup_valid"] if guarded_observation else
                          ["visible(object)", *[f"fresh_pose({name})" for name in initial], "benchmark_setup_valid"]),
        "execution": {"entrypoint": "humanoid_skill_lab.skills.protocol:run",
                      "timeout_s": float(manifest.get("episode_seconds",22.0))},
        "success_criterion": "benchmark_ordered_push_and_retreat" if any(r.startswith("waypoint_") for r in references) else "benchmark_push_and_retreat",
        "observation_policy": {"initial_visibility_required":not guarded_observation,
                               "fresh_pose_required_at_snapshot":True,
                               "snapshot_is_current_visibility":False},
        "declared_effects": ["object_in_region(object,target)"],
        "validation": {"status": manifest["status"],
                       "scope": manifest.get("validation_scope", "Controlled tabletop benchmark; not the reconstructed room or real hardware"),
                       "acquisition_type": manifest["acquisition_type"],
                       "frozen_test": manifest.get("frozen_test"),
                       "symbolic_rules_validated": manifest["symbolic_rules_validated"],
                       "evidence": ["manifest.json", "evidence.json"]},
    }


def load_package(directory):
    directory = Path(directory).resolve()
    contract = json.loads((directory / "skill.contract.json").read_text())
    if contract["protocol_version"] != "1.0":
        raise ValueError("Unsupported robot skill protocol version")
    impl = contract["implementation"]
    if impl["kind"] != "stage_program":
        raise ValueError("This adapter supports stage_program only")
    if type(impl.get('schema_version',1)) is not int or impl.get('schema_version',1) not in {1,2,3}:
        raise ValueError('Unsupported stage-program payload schema version')
    path = (directory / impl["path"]).resolve()
    if not path.is_relative_to(directory):
        raise ValueError("Implementation must remain within its package")
    program = load(path)
    if any(stage["primitive"] in V3_PRIMITIVES for stage in program["stages"]) and impl.get("schema_version") != 3:
        raise ValueError("This skill uses a primitive that requires payload schema version 3")
    if (canonical_hash(program) != impl["sha256"] or program["name"] != contract["name"]
            or program["version"] != contract["skill_version"]):
        raise ValueError("Skill identity or digest mismatch; re-export after revision")
    timeout = contract["execution"]["timeout_s"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 240:
        raise ValueError("Invalid package timeout")
    return contract, program


def run(ctx: SkillContext, inputs: dict, *, package) -> SkillResult:
    """Execute a package. Completion alone never establishes task success.

    Invalid packages/inputs raise before motion. Host exceptions propagate after
    stop(), so infrastructure errors cannot become successful task results.
    """
    contract, program = load_package(package)
    expected = contract["inputs"]
    if set(inputs) != set(expected) or any(inputs[k] != v["const"] for k, v in expected.items()):
        raise ValueError("Expected the package's fixed object and target bindings")
    runtime = SkillRuntime(program, ctx.provider)
    started = previous = ctx.now()
    def result(status, reason, assessment=None):
        a = assessment or Assessment(Truth.UNKNOWN)
        return SkillResult(status, reason, a.measurements, a.evidence, list(runtime.events))
    try:
        if not math.isfinite(started):
            raise ValueError("Host clock must be finite and monotonic")
        if ctx.cancelled():
            return result("cancelled", "host_cancelled")
        belief = ctx.observe()
        for condition in contract["preconditions"]:
            value = ctx.check(condition, belief)
            if value != Truth.TRUE:
                return result("precondition_unmet", f"{condition}: {value}")
        while True:
            now = ctx.now()
            if not math.isfinite(now) or now < previous:
                raise ValueError("Host clock must be finite and monotonic")
            previous = now
            if ctx.cancelled():
                return result("cancelled", "host_cancelled")
            if now - started >= contract["execution"]["timeout_s"]:
                return result("timeout", "package_deadline")
            runtime.update(now, ctx.observe())
            if runtime.outcome == "completed":
                a = ctx.assess(contract["success_criterion"])
                return result("success" if a.success == Truth.TRUE else "failure",
                              "criterion_satisfied" if a.success == Truth.TRUE else "success_not_established", a)
            if runtime.outcome != "running":
                return result(runtime.outcome, runtime.reason or runtime.outcome)
            ctx.advance()
            if ctx.now() <= now:
                raise ValueError("Host advance() must advance simulation time")
    finally:
        ctx.stop()
