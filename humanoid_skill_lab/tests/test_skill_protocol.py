"""Protocol boundaries: unknown conditions, outcomes, cancellation and integrity."""
import json
from pathlib import Path

import pytest

from humanoid_skill_lab.exploration.curriculum import adapt_program
from humanoid_skill_lab.skills.protocol import Assessment, load_package, push_contract, run
from humanoid_skill_lab.types import BeliefState, Pose, Truth


@pytest.fixture
def package(tmp_path):
    program = {"name": "test_hold", "version": 1, "max_transitions": 1,
               "stages": [{"id": "hold", "primitive": "wait", "parameters": {"duration": .1}}]}
    manifest = {"status": "unvalidated_baseline", "acquisition_type": "parameter_refinement",
                "symbolic_rules_validated": False}
    (tmp_path / "skill.json").write_text(json.dumps(program))
    (tmp_path / "skill.contract.json").write_text(json.dumps(push_contract(program, manifest)))
    return tmp_path


class Host:
    def __init__(self, precondition=Truth.TRUE, success=Truth.TRUE):
        self.provider = self
        self.t = 0.
        self.precondition = precondition
        self.success = success
        self.stopped = False
        self.samples = 0
        self.cancel_at = float("inf")

    def sample(self, now, offsets):
        self.samples += 1
        return None, None

    def now(self): return self.t
    def observe(self): return BeliefState(self.t, {}, {})
    def check(self, condition, belief): return self.precondition
    def cancelled(self): return self.t >= self.cancel_at
    def advance(self): self.t += .1
    def assess(self, criterion): return Assessment(self.success, {"goal_error_m": .01}, ["run/metrics.json"])
    def stop(self): self.stopped = True


INPUTS = {"object": "object", "target": "target"}


@pytest.mark.parametrize("truth", [Truth.UNKNOWN, Truth.FALSE])
def test_precondition_blocks_motion(package, truth):
    host = Host(precondition=truth)
    result = run(host, INPUTS, package=package)
    assert result.status == "precondition_unmet"
    assert host.stopped and host.samples == 0


@pytest.mark.parametrize("truth, status", [(Truth.TRUE, "success"), (Truth.FALSE, "failure"),
                                          (Truth.UNKNOWN, "failure")])
def test_completion_requires_independent_success(package, truth, status):
    host = Host(success=truth)
    result = run(host, INPUTS, package=package)
    assert result.status == status
    assert result.evidence == ["run/metrics.json"]
    assert host.stopped


def test_cancel_during_motion(package):
    host = Host()
    host.cancel_at = .1
    assert run(host, INPUTS, package=package).status == "cancelled"
    assert host.stopped


def test_deadline_stops_motion(package):
    path = package / "skill.contract.json"
    contract = json.loads(path.read_text())
    contract["execution"]["timeout_s"] = .05
    path.write_text(json.dumps(contract))
    host = Host()
    assert run(host, INPUTS, package=package).status == "timeout"
    assert host.stopped


def test_host_error_stops_motion(package):
    host = Host()
    host.advance = lambda: None
    with pytest.raises(ValueError, match="advance"):
        run(host, INPUTS, package=package)
    assert host.stopped


@pytest.mark.parametrize(("source", "frame", "age", "root"), [
    ("oracle", "robot_base", 0., None),
    ("proprioception", "robot_base", 0., None),
    ("camera", "world", 0., None),
    ("camera", "robot_base", .01, None),
    ("camera", "robot_base", 0., (0., 0., .76)),
])
def test_protocol_rejects_privileged_or_stale_belief(package, source, frame, age, root):
    host = Host()
    host.observe = lambda: BeliefState(host.t, {
        "object": Pose((.4, 0., .2), (1., 0., 0., 0.), frame, host.t - age, source),
    }, {}, root_position=root)
    with pytest.raises(ValueError, match="current onboard"):
        run(host, INPUTS, package=package)
    assert host.stopped and host.t == 0.


def test_protocol_rechecks_belief_after_advancing(package):
    host = Host()
    host.observe = lambda: BeliefState(host.t, {}, {}, root_position=(0., 0., .76) if host.t else None)
    with pytest.raises(ValueError, match="current onboard"):
        run(host, INPUTS, package=package)
    assert host.stopped and host.t == .1


def test_protocol_rejects_a_stale_frame_even_without_poses(package):
    host = Host()
    host.t = .3
    host.observe = lambda: BeliefState(0., {}, {})
    with pytest.raises(ValueError, match="current onboard"):
        run(host, INPUTS, package=package)
    assert host.stopped and host.t == .3


def test_changed_program_requires_reexport(package):
    path = package / "skill.json"
    program = json.loads(path.read_text())
    program["stages"][0]["parameters"]["duration"] = .2
    path.write_text(json.dumps(program))
    with pytest.raises(ValueError, match="digest"):
        load_package(package)


def test_bindings_are_not_arbitrary_objects(package):
    host = Host()
    with pytest.raises(ValueError, match="bindings"):
        run(host, {"object": "another_cube", "target": "target"}, package=package)
    assert host.samples == 0


@pytest.mark.parametrize('version',[999,True,'2'])
def test_unsupported_payload_version_blocks_execution(package,version):
    path=package/'skill.contract.json';contract=json.loads(path.read_text())
    contract['implementation']['schema_version']=version;path.write_text(json.dumps(contract))
    host=Host()
    with pytest.raises(ValueError,match='payload schema'):
        run(host,INPUTS,package=package)
    assert host.samples==0


def test_adaptive_package_declares_schema_and_root_observation(package):
    source = Path(__file__).resolve().parents[2] / "skill_library/push_active_perception_20261126/skill.json"
    program = adapt_program(json.loads(source.read_text()), "hybrid_approach")
    contract_path = package / "skill.contract.json"
    manifest = {"status": "experimental", "acquisition_type": "bounded_parameter_search",
                "symbolic_rules_validated": False}
    contract = push_contract(program, manifest)
    (package / "skill.json").write_text(json.dumps(program))
    contract_path.write_text(json.dumps(contract))
    assert load_package(package) == (contract, program)
    assert contract["implementation"]["schema_version"] == 3
    assert "timestamped world-frame root position" in contract["requirements"]
    host = Host()
    assert run(host, INPUTS, package=package).reason == "spatial_memory_unavailable"
    assert host.stopped and host.t == 0.
    contract["implementation"]["schema_version"] = 2
    contract_path.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="requires payload schema version 3"):
        load_package(package)


@pytest.mark.parametrize(("primitive", "position", "schema_version", "reason"), [
    ("navigate_waypoint", [.1, 0.], 3, "onboard_navigation_unavailable"),
    ("move_root_world", [.1, 0., .76], 2, "onboard_navigation_unavailable"),
    ("move_hand_world", [.4, -.2, .65], 2, "onboard_manipulation_unavailable"),
])
def test_authored_motion_cannot_bypass_onboard_planning(package, primitive, position, schema_version, reason):
    program = json.loads((package / "skill.json").read_text())
    program["frame"] = "episode"
    program["stages"][0].update(
        primitive=primitive,
        parameters={"duration": 2., "position": position},
    )
    manifest = {"status": "experimental", "acquisition_type": "parameter_refinement",
                "symbolic_rules_validated": False}
    contract = push_contract(program, manifest)
    contract["implementation"]["schema_version"] = schema_version
    (package / "skill.json").write_text(json.dumps(program))
    (package / "skill.contract.json").write_text(json.dumps(contract))

    host = Host()
    host.observe = lambda: pytest.fail("Archived motion must stop before requesting observations")
    host.check = lambda *_: pytest.fail("Archived motion must stop before checking preconditions")
    result = run(host, INPUTS, package=package)
    assert result.status == "precondition_unmet"
    assert result.reason == reason
    assert host.stopped and host.samples == 0 and host.t == 0.


def test_migrated_push_preserves_program_and_evidence():
    root = Path(__file__).resolve().parents[2]
    contract, program = load_package(root / "skill_library/push_camera_20261124")
    assert program["version"] == 2
    assert contract["validation"]["frozen_test"]["successes"] == 1
    assert contract["validation"]["frozen_test"]["episodes"] == 2
    assert contract["validation"]["symbolic_rules_validated"] is False
