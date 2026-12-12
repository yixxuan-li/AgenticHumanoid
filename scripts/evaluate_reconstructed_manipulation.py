"""Evaluate stationary manipulation in reconstructed scenes."""
import argparse
import json
from pathlib import Path
import traceback

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from test_onboard_stationary_pick import ROOT, run
from humanoid_skill_lab.exploration.llm_worker import GPTError, invoke_worker
from humanoid_skill_lab.integrations import tabletop
from humanoid_skill_lab.perception.astra_detector import AstraObjectDetector, MODEL, preflight, write_astra_config
from humanoid_skill_lab.perception.warp_scene import WarpSceneCamera, registered_splats

RGB_GROUPS = (0, 1, 2)
DEPTH_GROUPS = (0, 1, 2, 5)
TRIALS = (
    ("lift_hold", "nominal", "Lift the red apple and keep holding it."),
    ("pick_place", "nominal", "Put the red apple on the green square."),
    ("pick_place", "shifted_marker", "Put the red apple on the green square."),
    ("lift_hold", "hidden_object", "Lift the red apple and keep holding it."),
)


class TrialVideo:
    """Render both views from a copy of the same simulation state."""
    fps = 25
    width = 480
    height = 360

    def __init__(self, path, make_camera):
        self.path = path
        self.make_camera = make_camera
        self.renderer = None
        self.writer = None
        self.next_frame = 0.
        self.last_frame = None

    def record(self, model, data, camera, phase):
        if data.time + 1e-6 < self.next_frame:
            return
        if self.renderer is None:
            self.renderer = self.make_camera(model, data, "office_overview", (self.width, self.height))
            self.snapshot = mujoco.MjData(model)
            self.writer = imageio.get_writer(self.path, fps=self.fps, codec="libx264", quality=8)
        mujoco.mj_copyData(self.snapshot, model, data)
        mujoco.mj_kinematics(model, self.snapshot)
        mujoco.mj_camlight(model, self.snapshot)
        self.renderer.update_kinematics(self.snapshot)
        overview = self.renderer.render_rgb()
        camera.hybrid_renderer.update_kinematics(self.snapshot)
        head = cv2.resize(camera.hybrid_renderer.render_rgb(), (self.width, self.height))
        frame = np.zeros((self.height + 56, 2 * self.width, 3), dtype=np.uint8)
        frame[28:28 + self.height, :self.width] = overview
        frame[28:28 + self.height, self.width:] = head
        self.label(frame, "Third-person", (12, 20))
        self.label(frame, "Onboard head camera", (self.width + 12, 20))
        self.label(frame, f"{data.time:.2f} s   {phase.replace('_', ' ')}", (12, self.height + 44))
        self.writer.append_data(frame)
        self.last_frame = frame
        self.next_frame += 1. / self.fps

    @staticmethod
    def label(frame, text, origin):
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (240, 240, 240), 1, cv2.LINE_AA)

    def finish(self, metrics, passed):
        frame = self.last_frame.copy()
        status = "Passed" if passed else "Failed"
        detail = (metrics["first_failure"] or "").replace("_", " ").replace(":", ": ")
        self.label(frame, f"{status}  {detail}".rstrip(), (self.width + 12, self.height + 44))
        for _ in range(self.fps):
            self.writer.append_data(frame)

    def close(self):
        try:
            if self.writer is not None:
                self.writer.close()
        finally:
            self.renderer = None


def configure_fixture(spec, directory, *, hidden, object_name, workcell):
    """Set up physical props and spawn pose on the evaluator side."""
    fixture = mujoco.MjSpec.from_file(str(ROOT / "humanoid_skill_lab/scenes/tabletop.xml"))
    if workcell is None:
        asset = tabletop.layout(seed=0)[1]
        orientation = tabletop.FRAME * Rotation.from_euler("z", np.pi)
        spawn = asset - orientation.apply([.45, -.18, 0.])
        support_height = tabletop.HEIGHT
        overview_target = np.array([4.08, 2.74, .78])
        tabletop.configure(spec, (), None)
    else:
        orientation = Rotation.from_euler("z", workcell["yaw"])
        spawn = np.array(workcell["position"], dtype=float)
        support_height = tabletop.WORKCELL_TABLE_HEIGHT
        asset = np.r_[spawn[:2], support_height] + orientation.apply([.45, -.18, 0.])
        overview_target = asset + [0., 0., .04]
        table_rotation = orientation * Rotation.from_euler("z", -np.pi / 2)
        tabletop.configure(spec, (), None, workcell_origin=np.r_[spawn[:2], 0.],
                           table_rotation=table_rotation)
    pelvis = spec.body("pelvis")
    pelvis.pos = [*spawn[:2], .76]
    pelvis.quat = orientation.as_quat(scalar_first=True)
    azimuth, elevation = np.deg2rad([35., -15.])
    forward = np.array([np.cos(azimuth) * np.cos(elevation),
                        np.sin(azimuth) * np.cos(elevation), np.sin(elevation)])
    position = overview_target - 1.65 * forward
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rotation = Rotation.from_matrix(np.column_stack((right, up, -forward)))
    spec.worldbody.add_camera(name="office_overview", pos=position, fovy=45.,
                              quat=rotation.as_quat(scalar_first=True))
    frame = spec.worldbody.add_frame(name="bench_frame")
    source_height = fixture.body("target").pos[2] - .003
    frame.pos = [*spawn[:2], support_height - source_height]
    frame.quat = orientation.as_quat(scalar_first=True)
    target = frame.attach_body(fixture.body("target"), prefix="bench_")
    target.name = "env_target"
    marker = spec.geom("bench_target_visual")
    marker.name = "env_target_visual"
    material = spec.add_material(name="bench_target", emission=1., rgba=marker.rgba)
    marker.material = material.name
    marker.rgba = [.5, .5, .5, 1.]
    marker.group = 2
    tabletop.add_asset(spec, object_name, asset, directory, hidden=hidden, orientation=orientation)


def plan(output, config, instruction, expected_task, bashrc, rgb):
    image = output / "initial_head.png"
    if not cv2.imwrite(str(image), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError("Could not save onboard RGB frame")
    answer = invoke_worker(
        "plan",
        {
            "prompt": (
                "Translate the operator's task intent into one supported stationary skill. "
                "Return JSON with exactly one field, task. Select lift_hold for lifting and "
                "keeping hold of the requested object, or pick_place for placing it on the green "
                "square. The controller independently validates visibility before grasping."
            ),
            "instruction": instruction,
            "image_paths": [str(image)],
        },
        config, output / "agent", bashrc=bashrc, inherit_credentials=not bashrc,
    )
    if answer != {"task": expected_task}:
        raise GPTError("The agent selected a plan that does not implement the instruction")
    return answer["task"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, help="Reconstructed scene bundle with a screened workcell")
    parser.add_argument("--object", choices=("apple", "orange"), default="apple",
                        help="Generated target object used by the evaluation fixture")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bashrc", action="store_true", help="Load the API key from interactive bash")
    parser.add_argument("--controller-only", action="store_true", help="Run physics diagnostics without the API")
    parser.add_argument("--detector", choices=("astra", "local"),
                        help="Select Astra vision or the frozen local detector")
    parser.add_argument("--video", action="store_true", help="Save synchronized third-person and onboard MP4s")
    parser.add_argument("--control", choices=("mode-1", "joint-pd"), default="mode-1",
                        help="ScaleBFM UMI-2 wrist control or the joint-PD baseline")
    parser.add_argument("--cartesian-wrist-reference", action="store_true",
                        help="Evaluate the mode-1 Cartesian wrist reference candidate")
    parser.add_argument("--occluded-finish", action="store_true",
                        help="Evaluate bounded continuation through verified hand occlusion")
    parser.add_argument("--active-view-retry", action="store_true",
                        help="Prefer a different wrist approach after a visibility dropout")
    parser.add_argument("--depth-trajectory", action="store_true",
                        help="Screen the proposed reach trajectory using current head depth")
    parser.add_argument("--depth-prefix", action="store_true",
                        help="Permit a verified short step when the full reach cannot be verified")
    parser.add_argument("--depth-detour", action="store_true",
                        help="Try depth-checked alternate wrist waypoints when the direct side approach is blocked")
    parser.add_argument("--side-grasp", choices=("left", "right"),
                        help="Fit the round target from depth and approach from the given side")
    parser.add_argument("--index-pinch", action="store_true",
                        help="Target and monitor the thumb–index pinch")
    parser.add_argument("--level-pinch", action="store_true",
                        help="Align the calibrated thumb and index contact patches horizontally")
    parser.add_argument("--stabilize-low-reach", action="store_true",
                        help="Stabilize the waist when the onboard wrist reference is low")
    parser.add_argument("--gentle-transfer", action="store_true",
                        help="Reduce wrist and torso reference slew during transfer")
    parser.add_argument("--level-place", action="store_true",
                        help="Use the nearby flat RGB-D marker and retain the grasp orientation during placement")
    parser.add_argument("--thumb-delay", type=float, default=.25)
    parser.add_argument("--latch-index-pinch", action="store_true",
                        help="Hold the thumb and index when their encoders indicate resistance")
    parser.add_argument("--preserve-lift-wrist", action="store_true",
                        help="Preserve the measured grasp orientation when lifting")
    args = parser.parse_args()
    if args.cartesian_wrist_reference and args.control != "mode-1":
        parser.error("--cartesian-wrist-reference requires --control mode-1")
    if args.depth_prefix and not args.depth_trajectory:
        parser.error("--depth-prefix requires --depth-trajectory")
    if args.depth_detour and not (args.depth_trajectory and args.side_grasp):
        parser.error("--depth-detour requires --depth-trajectory and --side-grasp")
    if not 0. <= args.thumb_delay <= .60:
        parser.error("--thumb-delay must be between 0 and 0.60 seconds")
    if args.latch_index_pinch and not args.index_pinch:
        parser.error("--latch-index-pinch requires --index-pinch")
    if args.gentle_transfer and not (args.level_place and args.cartesian_wrist_reference):
        parser.error("--gentle-transfer requires level placement and Cartesian wrist references")
    if args.stabilize_low_reach and not (args.side_grasp and args.cartesian_wrist_reference):
        parser.error("--stabilize-low-reach requires side grasp and Cartesian wrist references")
    if args.level_pinch and not args.index_pinch:
        parser.error("--level-pinch requires --index-pinch")
    scene = tabletop.SCENE
    splat_path = tabletop.SPLATS
    workcell = None
    if args.scene_dir is not None:
        scene = args.scene_dir / "scene.xml"
        splat_path = args.scene_dir / "scene.spz"
        workcell = json.loads((args.scene_dir / "workcell.json").read_text())["selected"][0]
    registration = json.loads(scene.with_name("manifest.json").read_text())
    splats = registered_splats(splat_path, registration["worldlabs_native_to_sim"])

    def make_camera(model, data, name, resolution):
        return WarpSceneCamera(model, data, name, splats, resolution=resolution,
                               rgb_groups=RGB_GROUPS, depth_groups=DEPTH_GROUPS,
                               contact_capacity=64, constraint_capacity=256)

    args.output.mkdir(parents=True, exist_ok=False)
    config = args.output / "astra.json"
    write_astra_config(config)
    detector = args.detector or ("local" if args.controller_only else "astra")
    if not args.controller_only or detector == "astra":
        preflight(config, args.output / "preflight", args.bashrc)
    results = []
    for task, case, instruction in TRIALS:
        target_description = tabletop.ASSETS[args.object].label
        instruction = instruction.replace("red apple", target_description)
        output = args.output / f"{task}_{case}"
        planner = None
        if not args.controller_only:
            def planner(rgb):
                return plan(output, config, instruction, task, args.bashrc, rgb)
        trial = {"task": task, "case": case, "instruction": instruction}
        video = TrialVideo(output / "synchronized.mp4", make_camera) if args.video else None
        object_detector = (AstraObjectDetector(target_description, config, output, bashrc=args.bashrc)
                           if detector == "astra" else None)
        try:
            metrics = run(
                output, scene=scene, task=task,
                configure_fixture=lambda spec: configure_fixture(
                    spec, output, hidden=case == "hidden_object", object_name=args.object, workcell=workcell,
                ),
                object_body=f"env_pick_{args.object}", object_vertices=tabletop.vertices(args.object),
                hybrid_camera_factory=make_camera,
                plan_task=planner, object_detector=object_detector, record_frame=video.record if video else None, shaded_robot=True,
                case=case, palm_yaw_deg=25., fingertip_target=True,
                tabletop_clearance=True, encoder_lift=True, keep_target_visible=True,
                scalebfm_mode=1 if args.control == "mode-1" else None,
                cartesian_wrist_reference=args.cartesian_wrist_reference,
                occluded_finish=args.occluded_finish,
                active_view_retry=args.active_view_retry,
                depth_trajectory=args.depth_trajectory,
                depth_prefix=args.depth_prefix,
                depth_detour=args.depth_detour,
                side_grasp={None: 0, "left": 1, "right": -1}[args.side_grasp],
                index_pinch=args.index_pinch,
                level_pinch=args.level_pinch, gentle_transfer=args.gentle_transfer,
                reach_lean=args.stabilize_low_reach,
                level_place=args.level_place,
                thumb_delay=args.thumb_delay, latch_pinch=args.latch_index_pinch,
                pinch_preload=.07 if args.latch_index_pinch else 0.,
                preserve_lift_wrist=args.preserve_lift_wrist,
                middle_curl=1.25, lift_ramp=.75, grip_gate=True, visual_place=True,
            )
            if case == "hidden_object":
                passed = (metrics["simulated_seconds"] == 0.
                          and metrics["first_failure"] in {
                              "pregrasp:missing_object", "pregrasp:unobserved_support",
                          })
            else:
                passed = metrics["success"]
            trial.update(status="passed" if passed else "failed",
                         first_failure=metrics["first_failure"], metrics=str(output / "metrics.json"))
            if video:
                video.finish(metrics, passed)
                trial["video"] = str(video.path)
        except GPTError as error:
            trial.update(status="agent_error", error=str(error))
        except Exception:
            (output / "runtime_error.log").write_text(traceback.format_exc())
            trial.update(status="runtime_error", log=str(output / "runtime_error.log"))
        finally:
            if video:
                video.close()
        results.append(trial)
        print(f"{task} {case}: {trial['status']} {trial.get('first_failure') or trial.get('error', '')}", flush=True)
        (args.output / "summary.json").write_text(json.dumps({
            "model": None if args.controller_only else MODEL,
            "scene": str(scene), "object": args.object,
            "detector": detector, "detector_model": MODEL if detector == "astra" else None,
            "renderer": "warp_gaussian_rgb_mesh_depth",
            "control": args.control,
            "cartesian_wrist_reference": args.cartesian_wrist_reference,
            "occluded_finish": args.occluded_finish,
            "active_view_retry": args.active_view_retry,
            "depth_trajectory": args.depth_trajectory,
            "depth_prefix": args.depth_prefix,
            "depth_detour": args.depth_detour,
            "side_grasp": args.side_grasp,
            "index_pinch": args.index_pinch,
            "level_pinch": args.level_pinch, "gentle_transfer": args.gentle_transfer,
            "reach_lean": args.stabilize_low_reach,
            "level_place": args.level_place,
            "thumb_delay_s": args.thumb_delay,
            "latch_index_pinch": args.latch_index_pinch,
            "preserve_lift_wrist": args.preserve_lift_wrist,
            "controller_only": args.controller_only, "trials": results,
        }, indent=2) + "\n")
    return int(any(trial["status"] != "passed" for trial in results))


if __name__ == "__main__":
    raise SystemExit(main())
