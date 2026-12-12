"""Unit tests for whole-body mobile manipulation skills (>=5 m) and Protocol v2.0 adapter."""
from dataclasses import replace
from pathlib import Path

import pytest

from humanoid_skill_lab.skills.protocol import Assessment, load_package, run
from humanoid_skill_lab.skills.protocol_adapters import wholebody_mobile_contract
from humanoid_skill_lab.skills.wholebody_mobile import default_spec, run_mobile_manipulation
from humanoid_skill_lab.types import BeliefState, Truth


class _MockMobileHost:
    def __init__(self, outcome: str = "completed"):
        self.provider = self
        self.t = 0.0
        self.outcome = outcome
        self.calls = []

    def now(self):
        return self.t

    def observe(self):
        return BeliefState(self.t, {}, {})

    def check(self, condition, belief):
        pytest.fail(f"Retired package evaluated a host precondition: {condition}")

    def cancelled(self):
        return False

    def advance(self):
        self.t += 0.02

    def execute_wholebody_mobile(self, program, inputs):
        self.calls.append((program["task_kind"], inputs["scene"]))
        self.t += 45.0
        return self.outcome

    def assess(self, criterion, finish_config=None):
        return Assessment(Truth.TRUE if self.outcome == "completed" else Truth.FALSE, {"criterion": criterion}, [])

    def stop(self):
        pass


@pytest.mark.parametrize("task_kind", ["ground_pick_5m", "bimanual_carry_5m", "bimanual_handoff_5m"])
@pytest.mark.parametrize("scene_name", ["coastal", "urban", "office"])
def test_only_fixture_directory_varies_across_scenes(task_kind, scene_name):
    spec = default_spec(task_kind, scene_name)
    baseline = default_spec(task_kind, "coastal")
    assert spec == replace(baseline, scene_dir=spec.scene_dir)
    assert spec.task_kind == task_kind
    assert spec.start_xy is None
    assert spec.end_xy is None


def test_legacy_mobile_runner_stops_before_creating_rollout(tmp_path):
    output = tmp_path / "rollout"
    with pytest.raises(RuntimeError, match="no_feasible_corridor"):
        run_mobile_manipulation(default_spec("ground_pick_5m"), output, device="cpu")
    assert not output.exists()


def test_wholebody_mobile_contract_rejects_short_travel():
    with pytest.raises(ValueError, match="min_travel_m >= 5.0"):
        wholebody_mobile_contract(
            {
                "name": "short_walk",
                "version": 1,
                "task_kind": "ground_pick_5m",
                "min_travel_m": 2.0,
                "walk_speed_m_s": 0.28,
            },
            name="short_walk",
            description="Too short",
            validation={},
        )


@pytest.mark.parametrize(
    "pkg_name,expected_kind",
    [
        ("ground_pick_5m_v1", "ground_pick_5m"),
        ("bimanual_carry_5m_v1", "bimanual_carry_5m"),
        ("bimanual_handoff_5m_v1", "bimanual_handoff_5m"),
    ],
)
def test_exported_wholebody_mobile_packages_load_but_block_legacy_execution(pkg_name, expected_kind):
    pkg_dir = Path("skill_library") / pkg_name
    contract, payload = load_package(pkg_dir)
    assert contract["protocol_version"] == "2.0"
    assert contract["implementation"]["kind"] == "wholebody_mobile_skill"
    assert payload["task_kind"] == expected_kind
    assert payload["min_travel_m"] >= 5.0

    host = _MockMobileHost("completed")
    result = run(host, {"scene": "urban"}, package=pkg_dir)
    assert result.status == "precondition_unmet"
    assert result.reason == "onboard_wholebody_mobile_unavailable"
    assert host.calls == []
