"""Simulator boundary for one fixed-base, instruction-conditioned lift trial."""
import json
from functools import partial
from pathlib import Path

import cv2
from scipy.spatial.transform import Rotation

from evaluate_reconstructed_manipulation import (
    DEPTH_GROUPS, RGB_GROUPS, ROOT, WarpSceneCamera, configure_fixture,
    registered_splats, run, tabletop,
)

from humanoid_skill_lab.perception.tabletop_color import color_target
from humanoid_skill_lab.skills.stationary_reach import pinch_feedback


def assets(scene):
    if scene == "office":
        return tabletop.SCENE, tabletop.SPLATS, None
    bundle = ROOT / "outputs/dex3_comparison_v2/scenes" / scene
    return bundle / "scene.xml", bundle / "scene.spz", bundle / "workcell.json"


def trial(out: Path, scene, obj, offset_mm, hidden, variant):
    scene_path, splat_path, cell_path = assets(scene)
    cell = json.loads(cell_path.read_text())["selected"][0] if cell_path else None
    manifest = json.loads(scene_path.with_name("manifest.json").read_text())
    splats = registered_splats(splat_path, manifest["worldlabs_native_to_sim"])

    def camera(model, data, name, resolution):
        return WarpSceneCamera(model, data, name, splats, resolution=resolution,
                               rgb_groups=RGB_GROUPS, depth_groups=DEPTH_GROUPS,
                               contact_capacity=64, constraint_capacity=256)

    def fixture(spec):
        configure_fixture(spec, out, hidden=hidden, object_name=obj, workcell=cell)
        orientation = Rotation.from_quat(spec.body("pelvis").quat, scalar_first=True)
        spec.body("env_pick_" + obj).pos[:] += orientation.apply([*offset_mm, 0]) / 1000

    label = tabletop.ASSETS[obj].label
    color = label.split()[0]
    detector = None
    if variant in ("surface", "color"):
        detector = partial(color_target, color=color, surface=variant == "surface")
    feedback = pinch_feedback if variant in ("servo", "short_lift") else None

    if variant == "level":
        feedback = partial(pinch_feedback, bias=(.016, .006, -.003))
    elif variant in ("center", "adaptive", "bidirectional"):
        feedback = partial(pinch_feedback, bias=(.024, .012, -.003))

    brake = partial(pinch_feedback, bias=(.006, -.003, .004)) if variant == "bidirectional" else None

    def record(model, data, sensor, phase):
        if phase == "start":
            obs = sensor.observe(data, "onboard_vision")
            cv2.imwrite(str(out / "head.png"), cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2BGR))

    if variant == "joint":
        metrics = joint_trial(out, scene_path, fixture, camera, label, "env_pick_" + obj)
    else:
        metrics = run(
            out, scene=scene_path, task="lift_hold", configure_fixture=fixture,
            object_body="env_pick_" + obj, hybrid_camera_factory=camera, record_frame=record,
            shaded_robot=True, case="nominal", palm_yaw_deg=25., fingertip_target=True,
            tabletop_clearance=True, encoder_lift=True, keep_target_visible=True,
            scalebfm_mode=1, cartesian_wrist_reference=True, side_grasp=-1,
            index_pinch=True, level_pinch=True, level_place=True, thumb_delay=.46,
            preserve_lift_wrist=True, middle_curl=1.25, lift_ramp=.75, grip_gate=True,
            visual_place=True, object_detector=detector, target_color=color if variant == "geometry" or feedback else None,
            pinch_feedback=feedback, adapt_feedback=variant in ("adaptive", "bidirectional"),
            brake_feedback=brake, encoder_lift_height=.085 if variant == "short_lift" else .12,
        )
    failure = metrics["first_failure"]
    if hidden:
        passed = metrics["simulated_seconds"] == 0 and failure in {
            "pregrasp:missing_object", "pregrasp:unobserved_support",
        }
    else:
        passed = metrics["success"] and metrics["final_contact_lift_s"] >= 1.
        if not passed and not failure:
            failure = "lost_contact"
    return dict(instruction=f"Lift the {label} and keep holding it.", passed=bool(passed), failure=failure, max_base_drift_m=metrics.get("max_base_drift_m"),
                **{k: metrics[k] for k in ("max_lift_m", "final_contact_lift_s", "contact_steps",
                                           "simulated_seconds", "last_reach_error_m")})


def joint_trial(out, scene_path, fixture, camera, label, body):
    """Keep physics state and the scoring loop on the simulator side."""
    import mujoco as mj
    import numpy as np
    from test_onboard_stationary_pick import (
        add_dex3_head_camera, build_robot_scene, fit_round_rgbd, observed_support_height,
    )
    from humanoid_skill_lab.perception.onboard_camera import OnboardCamera
    from humanoid_skill_lab.skills.joint_lift import plan

    def mount(spec):
        spec.body("pelvis").pos = [0, 0, .76]
        fixture(spec)
        weld = spec.add_equality(name="base_fixture", type=mj.mjtEq.mjEQ_WELD,
                                 objtype=mj.mjtObj.mjOBJ_BODY, name1="pelvis")
        # Body 2 is the world. Anchor at the pelvis to avoid a world-origin lever arm.
        weld.data[:3] = spec.body("pelvis").pos

    robot = ROOT / "vendor/ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof_dex3.xml"
    model = build_robot_scene(robot, scene_path, out / "fixture.xml", head_camera=True,
                              configure=mount, realistic_robot=True)
    if not np.isclose(model.opt.timestep, .005):
        raise ValueError("Joint servo requires 200 Hz")
    spec = mj.MjSpec.from_file(str(robot))
    spec.delete(spec.geom("floor"))
    add_dex3_head_camera(spec)
    cal = spec.compile()
    data = mj.MjData(model)
    joints = model.actuator_trnid[:, 0]
    names = [model.joint(int(j)).name for j in joints]
    meta = json.loads((ROOT / "checkpoints/scalebfm_m_metadata.json").read_text())
    defaults = dict(zip(meta["joint_names"], meta["default_dof_pos"]))
    defaults["right_elbow_joint"] = .8
    data.qpos[model.jnt_qposadr[joints]] = [defaults.get(n, 0.) for n in names]
    mj.mj_forward(model, data)
    obj = model.body(body).id
    hand = {i for i in range(model.nbody) if model.body(i).name.startswith("right_hand_")}
    start = data.xpos[obj, 2]
    pelvis = model.body("pelvis").id
    base = data.xpos[pelvis].copy()
    peak = drift = contacts = held = 0
    sensor = OnboardCamera(model, camera_name="head_rgbd", joint_names=names,
                           hybrid_renderer=camera(model, data, "head_rgbd", (320, 240)))
    try:
        obs = sensor.observe(data, "onboard_vision")
        cv2.imwrite(str(out / "head.png"), cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2BGR))
        controller, failure = plan(cal, names, obs, label, observed_support_height, fit_round_rgbd)
        if controller:
            for step in range(len(controller.commands)):
                data.ctrl[:] = controller.torque(sensor.joint_positions(data), step)
                mj.mj_step(model, data)
                lift = data.xpos[obj, 2] - start
                drift = max(drift, np.linalg.norm(data.xpos[pelvis] - base))
                peak = max(peak, lift)
                touching = False
                for contact in data.contact:
                    a, b = model.geom_bodyid[contact.geom]
                    if (a == obj and b in hand) or (b == obj and a in hand):
                        touching = True
                        break
                contacts += int(touching)
                held = held + 1 if touching and lift >= .05 else 0
    finally:
        sensor.close()
    duration = held * model.opt.timestep
    if not failure and duration < 1:
        failure = "contact" if not contacts else "lift" if peak < .05 else "lost_contact"
    return dict(first_failure=failure, success=duration >= 1., max_lift_m=peak,
                final_contact_lift_s=duration, contact_steps=contacts, max_base_drift_m=drift,
                simulated_seconds=data.time, last_reach_error_m=None)
