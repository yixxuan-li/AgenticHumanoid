"""Independent physical assessment of stationary cart pushes and hand-to-hand transfers."""

import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_onboard_cart_push import add_cart
from reconstructed_lift_trial import (
    assets,
    registered_splats,
    configure_fixture,
    ROOT,
    tabletop,
    WarpSceneCamera,
    RGB_GROUPS,
    DEPTH_GROUPS,
)
from test_onboard_stationary_pick import (
    add_dex3_head_camera,
    build_robot_scene,
    fit_round_rgbd,
    observed_support_height,
)
from humanoid_skill_lab.perception.onboard_camera import OnboardCamera
from humanoid_skill_lab.skills.joint_lift import plan


def setup(out, scene, task, obj, offset, control):
    scene_path, splat_path, cells = assets(scene)
    cell = json.loads(cells.read_text())["selected"][0]
    rotation = Rotation.from_euler("z", cell["yaw"])
    delta = rotation.apply([*offset, 0.0]) / 1000
    hidden = control == "hidden"

    def mount(spec):
        pelvis = spec.body("pelvis")
        if task == "cart":
            for geom in spec.geoms:
                if geom.name.startswith("env_atlas_") and geom.group == 1:
                    geom.group = 5
            pelvis.pos = cell["position"]
            pelvis.quat = rotation.as_quat(scalar_first=True)
            start = np.r_[pelvis.pos[:2], 0.0] + delta
            add_cart(spec, hidden, control == "blocked", start, rotation)
        else:
            configure_fixture(spec, out, hidden=hidden, object_name=obj, workcell=cell)
            spec.body("env_pick_" + obj).pos[:] += delta
        weld = spec.add_equality(
            name="base_fixture",
            type=mj.mjtEq.mjEQ_WELD,
            objtype=mj.mjtObj.mjOBJ_BODY,
            name1="pelvis",
        )
        weld.data[:3] = pelvis.pos

    robot = (
        ROOT
        / "vendor/ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof_dex3.xml"
    )
    model = build_robot_scene(
        robot,
        scene_path,
        out / "fixture.xml",
        head_camera=True,
        configure=mount,
        realistic_robot=True,
    )
    if not np.isclose(model.opt.timestep, 0.005):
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
    defaults["right_elbow_joint"] = 0.8
    data.qpos[model.jnt_qposadr[joints]] = [defaults.get(n, 0.0) for n in names]
    mj.mj_forward(model, data)
    manifest = json.loads(scene_path.with_name("manifest.json").read_text())
    splats = registered_splats(splat_path, manifest["worldlabs_native_to_sim"])
    renderer = WarpSceneCamera(
        model,
        data,
        "head_rgbd",
        splats,
        resolution=(320, 240),
        rgb_groups=RGB_GROUPS,
        depth_groups=DEPTH_GROUPS,
        contact_capacity=64,
        constraint_capacity=256,
    )
    sensor = OnboardCamera(
        model, camera_name="head_rgbd", joint_names=names, hybrid_renderer=renderer
    )
    return model, data, cal, names, sensor, rotation


def assess(model, data, sensor, ctrl, task, obj, rotation):
    cart = task == "cart"
    target = model.body("env_cart" if cart else "env_pick_" + obj).id
    start = data.xpos[target].copy()
    handle = model.geom("cart_handle").id if cart else None
    hands = {
        i: model.body(i).name.split("_")[0]
        for i in range(model.nbody)
        if model.body(i).name.startswith(("right_hand_", "left_hand_"))
    }
    right = left = held = overlap = 0
    peak = 0.0
    for step in range(len(ctrl.commands)):
        data.ctrl[:] = ctrl.torque(sensor.joint_positions(data), step)
        mj.mj_step(model, data)
        touching = set()
        for c in data.contact:
            a, b = model.geom_bodyid[c.geom]
            if (cart and handle not in c.geom) or target not in (a, b):
                continue
            partner = b if a == target else a
            if partner in hands:
                touching.add(hands[partner])
        lift = data.xpos[target, 2] - start[2]
        peak = max(peak, lift)
        right += int("right" in touching and (cart or lift >= 0.05))
        left += int("left" in touching and lift >= 0.05)
        overlap += int(len(touching) == 2 and lift >= 0.05)
        held = held + 1 if touching == {"left"} and lift >= 0.05 and right >= 40 else 0
    delta = rotation.inv().apply(data.xpos[target] - start)
    if cart:
        passed = (
            right > 0
            and delta[0] >= 0.08
            and abs(delta[1]) < 0.04
            and abs(delta[2]) < 0.03
            and data.xmat[target, 8] > 0.98
        )
    else:
        passed = held * model.opt.timestep >= 1.0
    return dict(
        passed=bool(passed),
        displacement_m=delta.tolist(),
        right_steps=right,
        left_steps=left,
        overlap_steps=overlap,
        receiver_only_s=held * model.opt.timestep,
        peak_m=peak,
    )


def trial(out: Path, scene, task, obj, offset, control):
    if task == "cart":
        from joint_push import push
    else:
        from joint_transfer import receive

    out.mkdir(parents=True, exist_ok=True)
    model, data, cal, names, sensor, rotation = setup(
        out, scene, task, obj, offset, control
    )
    try:
        obs = sensor.observe(data, "onboard_vision")
        cv2.imwrite(str(out / "head.png"), cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2BGR))
        if task == "cart":
            ctrl, reason = push(cal, names, obs)
        else:
            label = tabletop.ASSETS[obj].label
            ctrl, reason = plan(
                cal, names, obs, label, observed_support_height, fit_round_rgbd
            )
            if ctrl:
                receive(ctrl, label)
        if ctrl:
            metrics = assess(model, data, sensor, ctrl, task, obj, rotation)
            if control:
                metrics["passed"] = False
        else:
            stops = {
                "blocked": {"no_feasible_corridor"},
                "hidden": {
                    "handle_missing",
                    "pregrasp:missing_object",
                    "pregrasp:unobserved_support",
                },
            }
            metrics = dict(
                passed=reason in stops.get(control, set()) and data.time == 0
            )
        return dict(**metrics, reason=reason, simulated_seconds=data.time)
    finally:
        sensor.close()
