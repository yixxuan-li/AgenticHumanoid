import numpy as np
import pytest

from humanoid_skill_lab.perception.state_estimator import StateEstimator
from humanoid_skill_lab.skills.onboard_navigation import choose_visible_step, decide_step, estimate_floor
from humanoid_skill_lab.types import Observation


@pytest.mark.parametrize("mount", [
    '<camera name="head_rgbd"/>',
    '<body name="head_link"><camera name="head_rgbd"/></body>',
    '<body name="pelvis"><body name="wrist"><body name="head_link"><camera name="head_rgbd"/>'
    '</body></body></body>',
])
def test_onboard_camera_rejects_external_mount_even_with_head_camera_name(mount):
    import mujoco
    from humanoid_skill_lab.perception.onboard_camera import OnboardCamera

    model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{mount}</worldbody></mujoco>")
    with pytest.raises(ValueError, match="rigid head-camera mount"):
        OnboardCamera(model, camera_name="head_rgbd")


def visible_floor():
    x, y = np.meshgrid(np.linspace(.20, .95, 76), np.linspace(-.65, .65, 131))
    return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.76)))


def test_open_and_blocked_visible_footprints():
    floor = visible_floor()
    step = choose_visible_step(floor, (1.2, 0.))
    assert step.status == "step"
    assert step.goal_range_m == 1.2
    assert step.goal_bearing_rad == 0.
    arrived = choose_visible_step(floor, (.25, 0.))
    assert arrived.status == "arrived"
    assert arrived.goal_range_m == .25
    wall = np.column_stack((np.full(131, .45), np.linspace(-.65, .65, 131), np.full(131, -.45)))
    assert choose_visible_step(np.vstack((floor, wall)), (1.2, 0.)).status == "no_observed_clearance"


def test_missing_floor_does_not_authorize_step():
    floor = visible_floor()
    gap = floor[(floor[:, 0] < .38) | (floor[:, 0] > .70)]
    assert choose_visible_step(gap, (1.2, 0.)).status == "no_observed_clearance"


def test_closer_approach_still_requires_visible_clearance():
    floor = visible_floor()
    goal = (.28, 0.)
    assert choose_visible_step(floor, goal).status == "arrived"
    approach = choose_visible_step(floor, goal, approach_radius_m=.26)
    assert approach.status == "step"
    assert approach.forward_m == pytest.approx(.02)
    wall = np.column_stack((np.full(131, .45), np.linspace(-.65, .65, 131), np.full(131, -.45)))
    assert choose_visible_step(np.vstack((floor, wall)), goal,
                               approach_radius_m=.26).status == "no_observed_clearance"


def test_preferred_small_turn_still_requires_visible_clearance():
    floor = visible_floor()
    goal = (.9, .3)
    result = choose_visible_step(floor, goal, preferred_turn_limit_rad=.18)
    assert result.status == "step"
    assert result.turn_rad == .18
    assert result.goal_bearing_rad > result.turn_rad
    assert choose_visible_step(floor[floor[:, 0] < .38], goal,
                               preferred_turn_limit_rad=.18).status == "no_observed_clearance"


def test_shorter_step_requires_observed_ground():
    floor = visible_floor()
    result = choose_visible_step(floor[floor[:, 0] <= .51], (1.2, 0.))
    assert result.status == "step"
    assert 0 < result.forward_m < .20


@pytest.mark.parametrize(("depth", "intrinsics"), [
    (None, np.eye(3)),
    (np.ones(8), np.eye(3)),
    (np.ones((7, 8)), np.eye(3)),
    (np.ones((8, 8)), np.eye(2)),
    (np.ones((8, 8)), np.diag([0., 1., 1.])),
    (np.ones((8, 8)), np.diag([np.nan, 1., 1.])),
])
def test_invalid_depth_calibration_never_authorizes_a_step(depth, intrinsics):
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    obs = Observation(0., rgb, intrinsics, None, {}, "camera", depth, camera_name="head_rgbd")
    diagnostics = {}
    assert estimate_floor(None, "head_rgbd", [], obs, diagnostics) is None
    assert diagnostics["reason"] == "depth_unavailable"
    assert decide_step(None, "head_rgbd", [], obs).status == "depth_unavailable"
    assert StateEstimator("onboard_vision").update(obs).poses == {}


def test_navigation_uses_rendered_head_camera(tmp_path):
    import mujoco
    from scipy.spatial.transform import Rotation
    from humanoid_skill_lab.perception.onboard_camera import OnboardCamera
    from humanoid_skill_lab.perception.head_mount import add_dex3_head_camera
    from humanoid_skill_lab.provenance import ROOT
    from scene_reconstruction.scalebfm import build_robot_scene

    robot = ROOT / "vendor/ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof_dex3.xml"
    calibration = mujoco.MjSpec.from_file(str(robot))
    calibration.delete(calibration.geom("floor"))
    add_dex3_head_camera(calibration)
    robot_model = calibration.compile()
    ground = '<geom type="plane" size="3 3 .05" rgba=".3 .3 .3 1"/>'
    marker = '<geom type="box" pos="1.05 0 .005" size=".065 .065 .005" rgba=".02 .85 .06 1"/>'
    wall = '<geom type="box" pos=".52 0 .18" size=".03 .45 .18" rgba=".4 .4 .4 1"/>'
    states = []
    for index, obstacle in enumerate(("", wall)):
        source = tmp_path / f"layout{index}.xml"
        source.write_text(f"<mujoco><worldbody>{ground}{marker}{obstacle}</worldbody></mujoco>")
        model = build_robot_scene(robot, source, tmp_path / f"fixture{index}.xml", head_camera=True)
        data = mujoco.MjData(model)
        data.qpos[:7] = [0, 0, .76, 1, 0, 0, 0]
        mujoco.mj_forward(model, data)
        names = [model.joint(int(i)).name for i in np.argsort(model.jnt_qposadr)
                 if 7 <= model.jnt_qposadr[i] < 36]
        camera = OnboardCamera(model, camera_name="head_rgbd")
        try:
            obs = camera.observe(data, "onboard_vision")
            up, height = estimate_floor(robot_model, "head_rgbd", names, obs)
            np.testing.assert_allclose(up, [0., 0., 1.], atol=.02)
            assert abs(height - .76) < .015
            states.append(decide_step(robot_model, "head_rgbd", names, obs).status)
            if not obstacle:
                tilt = Rotation.from_euler("y", 48., degrees=True)
                data.qpos[3:7] = tilt.as_quat(scalar_first=True)
                mujoco.mj_forward(model, data)
                feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
                soles = np.isin(model.geom_bodyid, feet) & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
                data.qpos[2] += np.max(model.geom_size[soles, 0] - data.geom_xpos[soles, 2])
                mujoco.mj_forward(model, data)
                tilted = camera.observe(data, "onboard_vision")
                diagnostics = {}
                up, height = estimate_floor(robot_model, "head_rgbd", names, tilted, diagnostics)
                assert diagnostics["used_sole_plane_check"]
                np.testing.assert_allclose(up, tilt.inv().apply([0., 0., 1.]), atol=.02)
                assert abs(height - data.qpos[2]) < .02
        finally:
            camera.close()
    assert states[0] == "step"
    assert states[1] == "no_observed_clearance"
