"""Test a short stationary cart push using registered office RGB-D."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from evaluate_reconstructed_manipulation import DEPTH_GROUPS, RGB_GROUPS, tabletop
from test_onboard_stationary_pick import ROOT, TwoPointControl
from humanoid_skill_lab.perception.astra_detector import AstraObjectDetector, MODEL, preflight, write_astra_config
from humanoid_skill_lab.exploration.llm_worker import GPTError
from humanoid_skill_lab.perception.head_mount import add_dex3_head_camera
from humanoid_skill_lab.perception.onboard_camera import OnboardCamera
from humanoid_skill_lab.perception.relative_target import camera_kinematic_state
from humanoid_skill_lab.perception.warp_scene import WarpSceneCamera, registered_splats
from scene_reconstruction.scalebfm import build_robot_scene

FIXTURE_START = np.array([5.12, 2.92, 0.])
FIXTURE_YAW = Rotation.from_euler("z", 1.97)


def fixture(spec, hidden, blocked):
    """Build evaluation props independently of the controller."""
    tabletop.configure(spec, (), None)
    pelvis = spec.body("pelvis")
    pelvis.pos = FIXTURE_START + [0., 0., .76]
    pelvis.quat = FIXTURE_YAW.as_quat(scalar_first=True)
    spec.add_equality(name="base_fixture", type=mujoco.mjtEq.mjEQ_WELD,
                      objtype=mujoco.mjtObj.mjOBJ_BODY, name1="pelvis")
    add_cart(spec, hidden, blocked, FIXTURE_START, FIXTURE_YAW)


def add_cart(spec, hidden, blocked, start, orientation):
    cart = spec.worldbody.add_body(name="env_cart",
                                  pos=start + orientation.apply([.59, -.15, .075]),
                                  quat=orientation.as_quat(scalar_first=True))
    cart.add_freejoint()
    box = mujoco.mjtGeom.mjGEOM_BOX
    cart.add_geom(type=box, size=[.16, .15, .025], pos=[0., 0., .065],
                  rgba=[.18, .25, .29, 1.], mass=1., group=2)
    for lateral in (-.12, .12):
        cart.add_geom(type=box, size=[.014, .014, .33], pos=[-.13, lateral, .38],
                      rgba=[.18, .25, .29, 1.], mass=.08, group=2)
    cart.add_geom(type=box, name="cart_handle", size=[.018, .14, .016],
                  pos=[-.13, 0., .71], rgba=[.86, .035, .02, 1.],
                  mass=.12, group=4 if hidden else 2)
    if blocked:
        spec.worldbody.add_geom(name="env_cart_blocker", type=box, size=[.035, .40, .45],
                                pos=start + orientation.apply([.84, -.15, .45]),
                                quat=orientation.as_quat(scalar_first=True),
                                rgba=[.35, .35, .35, 1.], group=2)
    for index, (x, y) in enumerate(((-.12, -.16), (-.12, .16), (.12, -.16), (.12, .16))):
        wheel = cart.add_body(name=f"env_cart_wheel_{index}", pos=[x, y, -.024])
        wheel.add_joint(name=f"cart_wheel_{index}_axle", type=mujoco.mjtJoint.mjJNT_HINGE,
                        axis=[0., 1., 0.], damping=.015, actfrclimited=mujoco.mjtLimited.mjLIMITED_FALSE)
        wheel.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[.05, .018],
                       quat=[2**-.5, 2**-.5, 0., 0.], mass=.06,
                       rgba=[.12, .12, .12, 1.], group=2)


def forward_clear(observation, origin, axes, handle):
    """Require fresh depth support for both sides of the short cart advance."""
    points = handle + np.array([[.26, -.20, 0.], [.26, .20, 0.],
                               [.36, -.20, -.05], [.36, .20, -.05]])
    optical = (points - origin) @ axes
    image = optical @ observation.intrinsics.T
    if np.any(optical[:, 2] <= 0.):
        return False
    pixels = np.rint(image[:, :2] / image[:, 2:]).astype(int)
    height, width = observation.depth.shape
    x, y = pixels.T
    if np.any((x < 0) | (x >= width) | (y < 0) | (y >= height)):
        return False
    depth = observation.depth[y, x]
    return bool(np.all(np.isfinite(depth) & (depth >= optical[:, 2] + .02)))


def detect_handle(observation, origin, axes, object_mask=None):
    """Find a red horizontal handle with a coherent metric footprint."""
    hue, saturation, value = np.moveaxis(cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2HSV), -1, 0)
    depth = observation.depth
    red = ((hue < 12) | (hue > 170)) & (saturation > 150) & (value > 60)
    foreground = red if object_mask is None else object_mask
    foreground = foreground & np.isfinite(depth) & (depth > .05) & (depth < 2.)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8))
    intrinsics = observation.intrinsics
    rows, cols = np.nonzero(foreground)
    z = depth[rows, cols]
    optical = np.column_stack(((cols - intrinsics[0, 2]) * z / intrinsics[0, 0],
                               (rows - intrinsics[1, 2]) * z / intrinsics[1, 1], z))
    red_points = optical @ axes.T + origin
    point_labels = labels[rows, cols]
    for component in np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1:
        if stats[component, cv2.CC_STAT_AREA] < 30:
            break
        component_mask = point_labels == component
        component_depth = z[component_mask]
        # Gaussian RGB and mesh depth can disagree at silhouette pixels.
        # Fit the handle from the coherent near-planar depth layer.
        in_layer = component_mask & (np.abs(z - np.median(component_depth)) <= .035)
        if np.count_nonzero(in_layer) < 30:
            continue
        points = red_points[in_layer]
        anchor = np.median(points, axis=0)
        separation = np.abs(red_points - anchor)
        coplanar = red_points[(separation[:, 0] < .027) & (separation[:, 1] < .29)
                              & (separation[:, 2] < .030)]
        for candidate in (points, coplanar):
            if len(candidate) < 30:
                continue
            low, high = np.quantile(candidate, [.05, .95], axis=0)
            extent = high - low
            if .15 < extent[1] < .34 and extent[0] < .055 and extent[2] < .06:
                center = np.median(candidate, axis=0)
                center[1] = (low[1] + high[1]) / 2.
                return center
    return None


def run(output, splats, hidden, blocked, distance, bimanual=False, object_detector=None):
    output.mkdir(parents=True)
    robot = ROOT / "vendor/ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof_dex3.xml"
    model = build_robot_scene(robot, tabletop.SCENE, output / "fixture.xml",
                              head_camera=True, realistic_robot=True,
                              configure=lambda spec: fixture(spec, hidden, blocked))
    spec = mujoco.MjSpec.from_file(str(robot))
    spec.delete(spec.geom("floor"))
    add_dex3_head_camera(spec)
    calibration = spec.compile()
    data = mujoco.MjData(model)
    joints = model.actuator_trnid[:, 0]
    names = [model.joint(int(joint)).name for joint in joints]
    addresses = model.jnt_qposadr[joints]
    arm = np.array([i for i, name in enumerate(names)
                    if name.startswith(("right_shoulder", "right_elbow", "right_wrist"))])
    metadata = json.loads((ROOT / "checkpoints/scalebfm_m_metadata.json").read_text())
    defaults = dict(zip(metadata["joint_names"], metadata["default_dof_pos"], strict=True))
    initial = np.array([defaults.get(name, 0.) for name in names])
    initial[names.index("right_elbow_joint")] = .8
    data.qpos[addresses] = initial
    mujoco.mj_forward(model, data)
    control = TwoPointControl(robot, calibration, names, initial, arm, output, cartesian_reference=True)
    renderer = WarpSceneCamera(model, data, "head_rgbd", splats, rgb_groups=RGB_GROUPS,
                               depth_groups=DEPTH_GROUPS, contact_capacity=64, constraint_capacity=256)
    camera = OnboardCamera(model, camera_name="head_rgbd", joint_names=names, hybrid_renderer=renderer)
    limits = model.actuator_ctrlrange
    wrist_body = calibration.body("right_wrist_yaw_link").id
    left_wrist = calibration.body("left_wrist_yaw_link").id
    cart = model.body("env_cart").id
    initial_cart = data.xpos[cart].copy()
    cart_geoms = {g for g in range(model.ngeom)
                  if model.body(int(model.geom_bodyid[g])).name.startswith("env_cart")}
    hand_geoms = {g for g in range(model.ngeom)
                  if model.body(int(model.geom_bodyid[g])).name.startswith(
                      ("right_hand_", "right_wrist_", "left_hand_", "left_wrist_") if bimanual
                      else ("right_hand_", "right_wrist_"))}
    orientation = Rotation.from_matrix([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
    if bimanual:
        orientation = Rotation.from_matrix([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
        left_orientation = Rotation.from_matrix([[0., 0., -1.], [1., 0., 0.], [0., -1., 0.]])
    previous = initial.copy()
    push_start = None
    contact_steps = 0
    reason = "reach_timeout"
    try:
        for step in range(round(6. / model.opt.timestep)):
            encoders = data.qpos[addresses].copy()
            rates = (encoders - previous) / model.opt.timestep
            previous = encoders
            if step % 10 == 0:
                obs = camera.observe(data, "onboard_vision")
                if step == 0:
                    Image.fromarray(obs.rgb).save(output / "initial_head.png")
                    np.save(output / "initial_depth_m.npy", obs.depth)
                state, origin, axes = camera_kinematic_state(calibration, "head_rgbd", names, obs)
                mask = object_detector(obs) if object_detector is not None else None
                handle = detect_handle(obs, origin, axes, mask)
                if handle is None:
                    Image.fromarray(obs.rgb).save(output / "stop_head.png")
                    np.savez_compressed(output / "stop_rgbd.npz", depth=obs.depth,
                                        intrinsics=obs.intrinsics, encoders=encoders)
                    reason = "handle_missing"
                    break
                if not forward_clear(obs, origin, axes, handle):
                    Image.fromarray(obs.rgb).save(output / "stop_head.png")
                    reason = "no_feasible_corridor"
                    break
                wrist = state.xpos[wrist_body]
                lateral = .085 if bimanual else .035
                approach = handle + [-.13, -lateral, .006]
                left_approach = handle + [-.13, lateral, .006]
                aligned = np.linalg.norm(approach - wrist) < .035
                if bimanual:
                    aligned &= np.linalg.norm(left_approach - state.xpos[left_wrist]) < .035
                if push_start is None and aligned:
                    push_start = float(wrist[0])
                if push_start is not None and wrist[0] - push_start >= distance:
                    reason = "wrist_advance_complete"
                    break
                target = approach if push_start is None else handle + [-.065, -lateral, .006]
                control.command(target, orientation)
                if bimanual:
                    left_target = left_approach if push_start is None else handle + [-.065, lateral, .006]
                    control.command_left(left_target, left_orientation)
            if step % 4 == 0:
                control.update(encoders, rates, initial[arm])
            torque = 12. * (initial - encoders) - .4 * rates
            torque[control.indices] = control.torque(encoders, rates)
            data.ctrl[:] = np.clip(torque, *limits.T)
            mujoco.mj_step(model, data)
            # Evaluate contact after applying the onboard-selected command.
            contact_steps += int(any(
                set(contact.geom) & cart_geoms and set(contact.geom) & hand_geoms
                for contact in data.contact))
    finally:
        camera.close()
    displacement = FIXTURE_YAW.inv().apply(data.xpos[cart] - initial_cart)
    success = (not hidden and not blocked and contact_steps > 0 and displacement[0] >= distance
               and abs(displacement[1]) < .04 and abs(displacement[2]) < .03)
    result = dict(success=bool(success), hidden_control_passed=hidden and reason == "handle_missing"
                  and data.time == 0., blocked_control_passed=blocked and reason == "no_feasible_corridor"
                  and data.time == 0., stop_reason=reason, requested_m=distance,
                  cart_displacement_m=displacement.tolist(), contact_steps=contact_steps,
                  simulated_seconds=float(data.time), scalebfm_updates=control.updates, bimanual=bimanual)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distance", type=float, default=.08)
    parser.add_argument("--bimanual", action="store_true", help="Test opposed lateral two-wrist references")
    parser.add_argument("--detector", choices=("local", "astra"), default="local")
    parser.add_argument("--bashrc", action="store_true", help="Load the API key from interactive bash")
    args = parser.parse_args()
    if not .02 <= args.distance <= .10:
        parser.error("Stationary push distance must be between 0.02 and 0.10 metres")
    registration = json.loads(tabletop.SCENE.with_name("manifest.json").read_text())
    splats = registered_splats(tabletop.SPLATS, registration["worldlabs_native_to_sim"])
    args.output.mkdir(parents=True, exist_ok=False)
    config = args.output / "astra.json"
    if args.detector == "astra":
        write_astra_config(config)
        preflight(config, args.output / "preflight", args.bashrc)
    rows = {}
    for name, hidden, blocked in (("visible", False, False), ("hidden_handle", True, False),
                                  ("blocked", False, True)):
        output = args.output / name
        detector = (AstraObjectDetector("red horizontal cart handle", config, output, bashrc=args.bashrc)
                    if args.detector == "astra" else None)
        try:
            rows[name] = run(output, splats, hidden, blocked, args.distance, args.bimanual, detector)
        except GPTError as error:
            rows[name] = {"success": False, "hidden_control_passed": False,
                          "blocked_control_passed": False, "agent_error": str(error)}
        if detector is not None:
            rows[name]["detector_model"] = MODEL
    (args.output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=2), flush=True)
    return int(not (rows["visible"]["success"] and rows["hidden_handle"]["hidden_control_passed"]
                    and rows["blocked"]["blocked_control_passed"]))


if __name__ == "__main__":
    raise SystemExit(main())
