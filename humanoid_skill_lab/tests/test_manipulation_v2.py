import numpy as np
import pytest

from humanoid_skill_lab.perception.astra_detector import GPTError, segment
from humanoid_skill_lab.perception.manipulation_geometry import (
    Geometry,
    Uncertain,
    candidates,
    corridor,
    estimate,
    placement,
    pointmap,
)
from humanoid_skill_lab.skills import manipulation_v2 as agent
from humanoid_skill_lab.types import Observation


def frame():
    depth = np.ones((101, 101))
    depth[30:71, 30:71] = 0.5
    return Observation(
        0.0,
        np.zeros((101, 101, 3), np.uint8),
        np.array([[250, 0, 50], [0, 250, 50], [0, 0, 1]]),
        None,
        {"joint_position": []},
        "camera",
        depth,
        camera_name="head_rgbd",
    )


def test_direct_grayscale_grounding_and_boundaries():
    obs = frame()
    answer = {
        "visibility": "visible",
        "shape": "box",
        "attributes": "gray",
        "box": [200, 200, 800, 800],
        "points": [[500, 500]],
    }
    mask = segment(obs, answer)
    assert np.array_equal(mask, obs.depth == 0.5)
    for reason in ("missing", "ambiguous", "occluded"):
        assert not segment(obs, {"visibility": reason}).any()
    for p in ([[0, 0]], [[True, 400]], [[1.5, 400]], []):
        with pytest.raises(GPTError):
            segment(obs, dict(answer, points=p))
    points = pointmap(obs, np.zeros(3), np.eye(3))
    geom = estimate(points, mask, "box", np.zeros(3))
    assert np.allclose(geom.center, [0, 0, 0.5])
    assert geom.normal[2] == pytest.approx(-1)
    hands = {h: np.zeros(3) for h in ("left", "right")}
    result = candidates(geom, points[~mask], hands, hands)
    assert {c["kind"] for c in result} == {"side", "top", "pinch", "enveloping", "bimanual"}
    assert result[0]["score"] >= result[-1]["score"]
    obs.world_from_camera = np.eye(4)
    with pytest.raises(ValueError):
        segment(obs, answer)


def test_placement_checks_footprint():
    obs = frame()
    points = pointmap(obs, np.zeros(3), np.eye(3))
    mask = obs.depth == 0.5
    dest = estimate(points, mask, "container", np.zeros(3))
    obj = Geometry(np.ones(3), np.full(3, 0.035), np.eye(3), np.ones(3), 0.01, 1.0, "sphere")
    for relation in ("on", "inside"):
        assert np.allclose(placement(obj, dest, points, mask, relation), [0, 0, 0.5175], atol=0.005)
    with pytest.raises(Uncertain):
        placement(dest, dest, points, mask, "inside")


def test_corridor_rejects_payload_obstacle_and_missing_floor():
    x, y = np.mgrid[0:1:0.02, -0.7:0.7:0.02]
    cloud = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, -0.75)])

    def route(p):
        return corridor(p, np.array([0.0, 0.0, 1.0]), 0.75, 0.15, np.array([0.45, 0.0]))

    assert np.allclose(route(cloud), [0.3, 0.0])
    for p in (cloud[:5], np.vstack([cloud, [0.62, 0.0, 0.0]])):
        with pytest.raises(Uncertain, match="no_feasible_corridor"):
            route(p)


def test_modes_and_planning():
    for task, stages in agent.ROUTES.items():
        assert [agent.supported(task, m) for m in range(3)] == [
            task == "locomotion",
            task != "locomotion",
            True,
        ]
        plan = {
            "task": task,
            "stages": stages.split(),
            "target": "thing",
            "relation": "on",
            "destination": "table",
        }
        assert agent.validate_plan(plan, task)["task"] == task
        with pytest.raises(GPTError):
            agent.validate_plan(dict(plan, stages=["release"]), task)


def test_recovery_bound(monkeypatch, tmp_path):
    answers = iter(
        [{"task": "lift_hold", "stages": agent.ROUTES["lift_hold"].split(), "target": "item"}]
        + [{"action": "reacquire", "judgment": "unknown", "reason": "missing"}] * 4
    )
    monkeypatch.setattr(agent, "request", lambda *a, **kw: next(answers))
    log = []
    verdict, reason = agent.run_agent(
        "lift", "lift_hold", None, tmp_path, frame, pytest.fail, None, None, None, log
    )
    assert reason == "observe:reacquire" and verdict == "unknown" and len(log) == 4


def test_verify_retry_never_issues_motion(monkeypatch, tmp_path):
    actions = ["continue"] * 4 + ["retry", "continue"]
    responses = iter(
        [{"task": "lift_hold", "stages": agent.ROUTES["lift_hold"].split(), "target": "item"}]
        + [{"action": a, "judgment": "failure", "reason": "miss"} for a in actions]
    )
    monkeypatch.setattr(agent, "request", lambda *a, **kw: next(responses))
    monkeypatch.setattr(agent, "command", lambda *a: {})
    motions = []
    verdict, reason = agent.run_agent(
        "lift",
        "lift_hold",
        None,
        tmp_path,
        frame,
        lambda stage, cmd: motions.append(stage),
        None,
        None,
        None,
        [],
    )
    assert motions == ["approach", "grasp", "lift"]
    assert (verdict, reason) == ("failure", None)


def test_placement_needs_two_fresh_checks(monkeypatch, tmp_path):
    stages = agent.ROUTES["pick_place"].split()
    responses = iter(
        [
            {
                "task": "pick_place",
                "stages": stages,
                "target": "fruit",
                "destination": "tray",
                "relation": "inside",
            }
        ]
        + [{"action": "continue", "judgment": "success", "reason": "ok"}] * (len(stages) + 1)
    )
    monkeypatch.setattr(agent, "request", lambda *a, **kw: next(responses))
    monkeypatch.setattr(agent, "command", lambda *a: {})
    evidence = iter([True, False])
    monkeypatch.setattr(agent, "release_evidence", lambda *a: next(evidence))
    motions = []
    verdict, reason = agent.run_agent(
        "put",
        "pick_place",
        None,
        tmp_path,
        frame,
        lambda stage, cmd: motions.append(stage),
        None,
        None,
        None,
        [],
    )
    assert motions[-2:] == ["release", "settle"]
    assert (verdict, reason) == ("success", "verify:release_unconfirmed")


def test_astra_model_lock_and_unannotated_frame(monkeypatch, tmp_path):
    import cv2

    from humanoid_skill_lab.perception import astra_detector as detector

    config = tmp_path / "astra.json"
    detector.write_astra_config(config)
    obs = frame()
    obs.rgb[2, 3] = (146, 12, 8)
    seen = []

    def invoke(mode, payload, path, output, **kwargs):
        seen.append(mode)
        assert path == config and "gpt-6.3-astra" in path.read_text()
        if mode == "plan":
            return {"ready": True}
        assert "candidate_count" not in payload
        image = cv2.imread(payload["image_paths"][0])[:, :, ::-1]
        assert np.array_equal(image, obs.rgb)
        return {"visibility": "missing"}

    monkeypatch.setattr(detector, "invoke_worker", invoke)
    detector.preflight(config, tmp_path / "preflight")
    detect = detector.AstraObjectDetector("cup", config, tmp_path)
    assert not detect(obs).any()
    config.write_text('{"model":"fallback"}')
    with pytest.raises(GPTError):
        detect(obs)
    assert seen == ["plan", "perceive"]


def test_beside_requires_support_and_avoids_reference():
    x, y = np.mgrid[-0.3:0.31:0.005, -0.3:0.31:0.005]
    points = np.stack([x, y, np.zeros_like(x)], axis=-1)
    mask = x**2 + y**2 < 0.04**2
    points[mask, 2] = 0.1
    dest = estimate(points, mask, "cylinder", np.array([0.0, 0.0, 1.0]))
    obj = Geometry(np.ones(3), np.full(3, 0.04), np.eye(3), np.ones(3), 0.005, 1.0, "box")
    pose = placement(obj, dest, points, mask, "beside")
    assert 0.06 < np.linalg.norm(pose[:2]) < 0.20
    assert pose[2] == pytest.approx(0.02)
    points[~mask] = np.nan
    with pytest.raises(Uncertain):
        placement(obj, dest, points, mask, "beside")


def test_latest_grasp_never_uses_unexecuted_crouch():
    obj = Geometry(np.array([0.4, -0.16, -0.55]), np.full(3, 0.06), np.eye(3), np.ones(3), 0.005, 1.0, "box")
    wrists = {h: np.zeros(3) for h in ("left", "right")}
    obstacles = np.array([[1.0, 1.0, 1.0]])
    assert not any(c["feasible"] for c in candidates(obj, obstacles, wrists, wrists))
    assert any(
        c["feasible"] and c["lowering_m"] > 0
        for c in candidates(obj, obstacles, wrists, wrists, lowering=0.4)
    )


@pytest.mark.parametrize("fault", [None, "no_contact", "no_lift", "outside", "moving", "no_release", "fall"])
def test_independent_placement_evaluator(fault):
    import mujoco

    from humanoid_skill_lab.evaluation.manipulation_v2 import ManipulationEvaluator

    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".005"/>
      <worldbody>
        <body name="pelvis" pos="0 0 .76"/>
        <body name="right_hand_index_1_link" mocap="true" pos="0 0 .5">
          <geom type="sphere" size=".02"/>
        </body>
        <body name="env_pick_orange" pos="0 0 .05">
          <freejoint/><geom type="sphere" size=".04"/>
        </body>
        <geom name="env_calibrated_desk_top" type="box" pos=".3 0 0" size=".20 .20 .01"/>
      </worldbody>
    </mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    evaluator = ManipulationEvaluator(
        model, data, {"task": "pick_place", "object": "orange", "relation": "on"}
    )

    def sample(seconds, touching):
        data.mocap_pos[0] = data.qpos[:3] + [0.0, 0.0, 0.059 if touching else 0.25]
        mujoco.mj_forward(model, data)
        for _ in range(round(seconds / model.opt.timestep)):
            evaluator.sample(data)

    if fault != "no_lift":
        data.qpos[2] = 0.16
    sample(1.1, fault != "no_contact")
    data.qpos[:3] = [0.48 if fault == "outside" else 0.30, 0.0, 0.049]
    if fault == "moving":
        data.qvel[0] = 0.1
    if fault == "fall":
        model.body("pelvis").pos[2] = 0.30
    sample(0.3, fault == "no_release")
    assert evaluator.metrics()["physical_success"] is (fault is None)
    if fault in ("no_contact", "no_lift", "outside", "moving", "no_release"):
        assert evaluator.metrics()["placement_center_distance_m"] is None


@pytest.mark.parametrize("mode,gain", [(0, 0.43), (2, 0.53)])
def test_walking_ramp_preserves_current_heading_and_height(mode, gain):
    route = np.array([0.24, -0.18])
    assert np.allclose(agent.walking_reference(route, mode, 0, -0.01), [0, 0, -0.01])
    half = agent.walking_reference(route, mode, 0.125, 0.02)
    assert np.allclose(half, np.r_[route * gain / 2, 0.02])
    for elapsed in (0.25, 1.5):
        assert np.allclose(agent.walking_reference(route, mode, elapsed, 0), np.r_[route * gain, 0])


def test_approach_lead_is_bounded_by_encoder_position():
    wrist = np.array([0.2, -0.1, 0.05])
    for delta in (np.zeros(3), np.array([0.01, 0.01, -0.01])):
        assert np.allclose(agent.approach_reference(wrist, wrist + delta), wrist + delta)
    goal = wrist + [0.3, 0.0, -0.4]
    assert np.allclose(agent.approach_reference(wrist, goal), wrist + [0.072, 0, -0.096])


def test_balance_limit_ends_approach_without_retry(monkeypatch, tmp_path):
    task = "ground_pickup"
    responses = iter([
        {"task": task, "stages": agent.ROUTES[task].split(), "target": "fruit"},
        *[{"action": "continue", "judgment": "unknown", "reason": "visible"}] * 2,
    ])
    monkeypatch.setattr(agent, "request", lambda *a, **kw: next(responses))
    monkeypatch.setattr(agent, "command", lambda *a: {})

    def stop(stage, cmd):
        assert stage == "approach"
        raise Uncertain("balance_limit")

    result = agent.run_agent("pick up fruit", task, None, tmp_path, frame, stop, None, None, None, [])
    assert result == ("unknown", "approach:balance_limit")
