from types import SimpleNamespace

import numpy as np

from humanoid_skill_lab.skills import stationary_reach
from humanoid_skill_lab.types import Observation


def test_occluded_finish_requires_fresh_measured_hand_and_clear_sides(monkeypatch):
    def body(key):
        return SimpleNamespace(id=0, name="right_hand_palm_link")

    robot = SimpleNamespace(body=body, geom_bodyid=[0])
    state = SimpleNamespace(xpos=np.array([[0., 0., .38]]))
    monkeypatch.setattr(stationary_reach, "camera_kinematic_state",
                        lambda *_: (state, np.zeros(3), np.eye(3)))
    monkeypatch.setattr(stationary_reach.mujoco, "mj_comPos", lambda *_: None)

    def hand_intersection(model, data, origin, ray, groups, static, exclude, result):
        result[0] = 0
        return .40 / ray[2]

    monkeypatch.setattr(stationary_reach.mujoco, "mj_ray", hand_intersection)
    depth = np.ones((80, 80))
    depth[38:43, 38:43] = .40
    obs = Observation(.10, np.zeros((80, 80, 3), dtype=np.uint8),
                      np.array([[100., 0., 40.], [0., 100., 40.], [0., 0., 1.]]),
                      None, {}, "camera", depth, camera_name="head_rgbd")
    estimate = stationary_reach.FinalGraspEstimate(
        0., np.array([0., 0., .48]), np.array([0., 0., .42]), np.array([0., 0., 0., 1.]))
    check = stationary_reach.check_occluded_finish

    assert check(robot, "head_rgbd", [], obs, None) == "stale"
    assert check(robot, "head_rgbd", [], obs, estimate) == "verified"
    depth[40, 48] = .30
    assert check(robot, "head_rgbd", [], obs, estimate) == "clearance_unverified"
    depth[40, 40] = 1.
    assert check(robot, "head_rgbd", [], obs, estimate) == "target_contradicted"
    obs.timestamp = .31
    assert check(robot, "head_rgbd", [], obs, estimate) == "stale"


def test_depth_trajectory_rejects_intermediate_obstacles_and_unknown_depth():
    depth = np.ones((100, 100))
    obs = Observation(0., np.zeros((100, 100, 3), dtype=np.uint8),
                      np.array([[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]]),
                      None, {}, "camera", depth, camera_name="head_rgbd")
    start = np.array([-.20, 0., .50])
    centers = [[-.10, 0., .50], [0., 0., .50], [.10, 0., .50]]
    args = (obs, np.zeros(3), np.eye(3), start, centers)
    assert stationary_reach.wrist_path_depth_status(*args) == "clear"
    depth[50, 50] = .40
    assert stationary_reach.wrist_path_depth_status(*args) == "depth_conflict"
    depth[50, 50] = np.nan
    assert stationary_reach.wrist_path_depth_status(*args) == "unobserved"
