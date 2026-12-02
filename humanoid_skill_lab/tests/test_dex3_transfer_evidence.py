"""Regression checks for release and stabilization evidence."""
import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_skill_lab.evaluation.dex3_transfer import evaluate_transfer
from humanoid_skill_lab.perception.dex3_workcell import locate_marker


def test_stabilization_uses_the_terminal_hold_following_a_transient():
    position = np.zeros((90, 3))
    position[5:20, 2] = .15
    position[12:20, 0] = .2
    position[20:, 0] = .2
    hands = np.ones(90, dtype=bool)
    hands[20:] = False
    speed = np.zeros(90)
    speed[50] = .05
    support = ~hands
    samples = {"position": position, "hand_contact": hands, "thumb_contact": hands,
               "destination_contact": support, "speed": speed, "angular_speed": np.zeros(90),
               "collision": np.zeros(90), "fall": False}

    assert evaluate_transfer(samples, [.2, 0, 0])["success"]
    samples["inside_destination"] = np.zeros(90, dtype=bool)
    assert evaluate_transfer(samples, [.2, 0, 0])["first_failed_gate"] == "release"
    samples["inside_destination"][:] = True
    speed[-1] = .04
    assert evaluate_transfer(samples, [.2, 0, 0])["first_failed_gate"] == "stabilize"


def test_cube_fit_excludes_color_pixels_with_occluder_depth():
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    rgb[112:129, 152:169, 0] = 255
    depth = np.zeros((240, 320))
    depth[112:129, 152:169] = .50
    pose = (np.array([0., .48, 1.24]), np.eye(3), 75)
    frame = (np.zeros(3), Rotation.identity())

    fitted = locate_marker(rgb, depth, *pose, "block", workcell=frame, resting_cube=True)
    np.testing.assert_allclose(fitted, [0., .48, .74], atol=.004)
    depth[rgb[..., 0] > 0] = .53

    assert locate_marker(rgb, depth, *pose, "block", workcell=frame) is not None
    assert locate_marker(rgb, depth, *pose, "block", workcell=frame, resting_cube=True) is None
