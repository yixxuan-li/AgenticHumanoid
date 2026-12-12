import numpy as np
import pytest

from humanoid_skill_lab.evaluation.lift_curriculum import panel, score
from humanoid_skill_lab.perception.tabletop_color import color_target, raised_target, supported_center
from humanoid_skill_lab.types import Observation


def results(stage, n):
    rows = []
    for i, case in enumerate(panel(stage)):
        rows.append(dict(**case.fields(), status="completed", passed=i < n or case.hidden,
                         max_lift_m=.08, final_contact_lift_s=1.1,
                         failure="pregrasp:missing_object" if case.hidden else None,
                         simulated_seconds=0 if case.hidden else 5))
    return rows


@pytest.mark.parametrize("stage,count,next_stage", [("office", 18, "transfer"), ("transfer", 51, "expanded_tasks")])
def test_exact_threshold_and_controls(stage, count, next_stage):
    rows = results(stage, count)
    assert score(stage, rows)["next_stage"] == next_stage
    assert not score(stage, results(stage, count - 1))["gate_passed"]
    rows[-1]["simulated_seconds"] = .005
    assert not score(stage, rows)["gate_passed"]
    rows[-1]["simulated_seconds"] = 0
    rows[0]["final_contact_lift_s"] = .99
    assert not score(stage, rows)["gate_passed"]


def test_incomplete_duplicate_or_error_cannot_advance():
    rows = results("office", 20)
    with pytest.raises(ValueError):
        score("office", rows[:-1])
    with pytest.raises(ValueError):
        score("office", [rows[0], *rows[:-1]])
    rows[0]["status"] = "runtime_error"
    assert not score("office", rows)["gate_passed"]
    assert not score("development", results("development", 10))["gate_passed"]


def test_transfer_repeats_frozen_matrix_without_development_positions():
    dev = {c.offset_mm for c in panel("development")}
    qualify = {(c.obj, c.offset_mm) for c in panel("office") if not c.hidden}
    assert len(qualify) == 20 and not dev.intersection(xy for _, xy in qualify)
    transfer = panel("transfer")
    assert len({c.scene for c in transfer}) == 3
    for scene in {c.scene for c in transfer}:
        assert {(c.obj, c.offset_mm) for c in transfer if c.scene == scene and not c.hidden} == qualify


def tabletop():
    rgb = np.zeros((121, 121, 3), np.uint8)
    depth = np.full((121, 121), .8)
    rgb[45:62, 45:62, 1] = 255
    rgb[65:82, 65:82, 1] = 255
    depth[45:62, 45:62] = .75
    return Observation(0., rgb, np.array([[210., 0., 60.], [0., 210., 60.], [0., 0., 1.]]),
                       None, {"joint_position": []}, "camera", depth, camera_name="head_rgbd")


def test_current_depth_separates_green_target_from_flat_green_marker():
    obs = tabletop()
    origin, axes = np.array([0., 0., .8]), np.diag([1., -1., -1.])
    mask = raised_target(obs, "green", origin, axes)
    assert np.array_equal(mask, obs.depth == .75)
    assert np.allclose(supported_center(obs, mask, origin, axes, 0.), [-.025, .025, .025])
    assert np.array_equal(color_target(obs, "green"), mask)
    assert not raised_target(obs, "orange", origin, axes).any()
    obs.depth[65:82, 65:82] = .75
    assert not raised_target(obs, "green", origin, axes).any()
    obs.depth[:] = np.nan
    assert not raised_target(obs, "green", origin, axes).any()


def test_feedback_is_damped_and_force_limited():
    from humanoid_skill_lab.skills.stationary_reach import pinch_feedback

    q = np.zeros(3)
    wrist = np.array([.015, 0., .008])
    assert np.allclose(pinch_feedback(q, wrist, np.eye(3), q), q)
    assert np.allclose(pinch_feedback(q, wrist, np.eye(3), np.ones(3)), [-8., -8., -8.])
    assert np.allclose(pinch_feedback(q, wrist - 1, np.eye(3), q), [8., 8., 8.])


def test_revision_selection_requires_complete_controls():
    from humanoid_skill_lab.evaluation.lift_curriculum import select_revision

    a = score("development", results("development", 5))
    b = score("development", results("development", 7))
    assert select_revision({"a": a, "b": b}) == "b"
    assert select_revision({"a": a, "b": a}) == "a"
    assert select_revision({"a": a, "b": dict(b, negative_stops=4)}) == "a"
    assert select_revision({"a": dict(a, negative_stops=0)}) is None
    with pytest.raises(ValueError):
        select_revision({"a": dict(a, errors=1)})


def test_gate_dispatch_cannot_skip_office(tmp_path, monkeypatch):
    import sys
    from scripts import iterate_reconstructed_lift as runner

    stages = []
    counts = {"office": 17, "transfer": 51}

    def evaluate(root, stage, variant, workers, required_identity=None):
        if stage == "transfer":
            assert required_identity == "frozen"
        stages.append(stage)
        return score(stage, results(stage, counts[stage])), "frozen"

    monkeypatch.setattr(runner, "evaluate", evaluate)
    monkeypatch.setattr(sys, "argv", ["runner", "--output", str(tmp_path)])
    runner.main()
    assert stages == ["office"]
    counts["office"] = 18
    stages.clear()
    runner.main()
    assert stages == ["office", "transfer"]


def test_different_revision_refused_before_launch(tmp_path, monkeypatch):
    from scripts import iterate_reconstructed_lift as runner

    monkeypatch.setattr(runner, "freeze", lambda *args: {"identity": "changed"})
    with pytest.raises(RuntimeError, match="Revision changed"):
        runner.evaluate(tmp_path, "transfer", "geometry", 1, "frozen")
    assert not (tmp_path / "transfer").exists()


def test_benchmark_reuses_matching_work_and_rejects_changed_inputs(tmp_path, monkeypatch):
    from scripts import iterate_reconstructed_lift as runner

    class NoWork:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, *args):
            pytest.fail("Unexpected rerun of a completed case")

    report_dir = tmp_path / "office"
    report_dir.mkdir()
    for i, row in enumerate(results("office", 18)):
        case = report_dir / f"trial_{i:03}"
        case.mkdir()
        runner.write(case / "result.json", row)
    runner.write(report_dir / "freeze.json", {"identity": "a"})
    monkeypatch.setattr(runner, "freeze", lambda variant, cases: {"identity": variant})
    monkeypatch.setattr(runner, "ProcessPoolExecutor", NoWork)
    report, identity = runner.evaluate(tmp_path, "office", "a", 1)
    assert identity == "a" and report["gate_passed"]
    with pytest.raises(RuntimeError, match="Changed inputs"):
        runner.evaluate(tmp_path, "office", "b", 1)


def test_joint_lift_tracks_relative_wrist_path_and_rejects_unreachable():
    from pathlib import Path
    import mujoco as mj
    from humanoid_skill_lab.skills.joint_lift import JointLift, PROFILES

    robot = Path(__file__).resolve().parents[2] / (
        "vendor/ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof_dex3.xml")
    model = mj.MjModel.from_xml_path(str(robot))
    names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    skill = JointLift(model, names, np.zeros(len(names)))
    for profile in PROFILES.values():
        poses, error = skill.gen(profile, np.array([.45, -.18, -.02]))
        assert error < .012
        ends = []
        for pose in poses[[0, -1]]:
            skill.d.qpos[skill.ax] = pose
            mj.mj_kinematics(model, skill.d)
            ends.append(skill.d.xpos[skill.w].copy())
        np.testing.assert_allclose(ends[1] - ends[0], [0., 0., .12], atol=.005)
    _, error = skill.gen(PROFILES["round"], np.array([2., 0., 0.]))
    assert error > .012


def test_cart_requires_depth_across_full_width_and_rejects_obstructions(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from joint_push import forward_clear

    obs = SimpleNamespace(depth=np.ones((240, 320)) * 2.,
                          intrinsics=np.array([[180., 0, 160.], [0, 180., 120.], [0, 0, 1.]]))
    origin = np.array([0., 0., .45])
    axes = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    handle = np.array([.45, 0., .35])
    assert forward_clear(obs, origin, axes, handle)
    obs.depth[:, 158:163] = 0.
    assert not forward_clear(obs, origin, axes, handle)
    obs.depth[:, 158:163] = .7
    assert not forward_clear(obs, origin, axes, handle)


def test_expanded_panels_share_positions_and_never_count_controls(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from iterate_reconstructed_transfer import cases
    for task, total, controls in (("cart", 12, 6), ("handoff", 60, 15)):
        rows = cases(task, False)
        assert sum(bool(r["control"]) for r in rows) == controls
        positives = [r for r in rows if not r["control"]]
        assert len(positives) == total
        matrix = {(r["obj"], tuple(r["offset"])) for r in positives}
        assert len(matrix) == total // 3
        assert len({r["scene"] for r in positives}) == 3
        assert all((0, 0) != xy for _, xy in matrix)
        assert all(r["offset"] == [0, 0] for r in cases(task, True))


def test_expanded_verifier_rejects_inconsistent_contact_and_control(monkeypatch):
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from verify_reconstructed_panels import read, verify_task

    lock, report = read(root / "reports/reconstructed_lift", "cart-confirmation")
    row = next(r for r in report["rows"] if r["passed"] and not r["control"])
    steps = row["right_steps"]
    row["right_steps"] = 0
    with pytest.raises(ValueError, match="Physical evidence"):
        verify_task("cart", lock, report, lock["lift"])
    row["right_steps"] = steps
    control = next(r for r in report["rows"] if r["control"])
    control["simulated_seconds"] = .005
    with pytest.raises(ValueError, match="Failed control"):
        verify_task("cart", lock, report, lock["lift"])
