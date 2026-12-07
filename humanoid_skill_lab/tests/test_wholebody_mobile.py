"""Unit tests for whole-body mobile manipulation skills (>=5 m) and Protocol v2.0 adapter."""
from pathlib import Path

import pytest

from humanoid_skill_lab.skills.protocol import Assessment, load_package, run
from humanoid_skill_lab.skills.protocol_adapters import wholebody_mobile_contract
from humanoid_skill_lab.skills.wholebody_mobile import DEFAULT_CORRIDORS, default_spec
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
        return Truth.TRUE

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
@pytest.mark.parametrize("scene_name", ["coastal", "urban"])
def test_default_spec_corridors_exceed_5m(task_kind, scene_name):
    spec = default_spec(task_kind, scene_name)
    assert spec.task_kind == task_kind
    dx = spec.end_xy[0] - spec.start_xy[0]
    dy = spec.end_xy[1] - spec.start_xy[1]
    assert (dx * dx + dy * dy) ** 0.5 >= 5.2
    assert scene_name in DEFAULT_CORRIDORS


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
def test_exported_wholebody_mobile_packages_load_and_run(pkg_name, expected_kind):
    pkg_dir = Path("skill_library") / pkg_name
    contract, payload = load_package(pkg_dir)
    assert contract["protocol_version"] == "2.0"
    assert contract["implementation"]["kind"] == "wholebody_mobile_skill"
    assert payload["task_kind"] == expected_kind
    assert payload["min_travel_m"] >= 5.0

    host = _MockMobileHost("completed")
    result = run(host, {"scene": "urban"}, package=pkg_dir)
    assert result.status == "success"
    assert host.calls == [(expected_kind, "urban")]
