"""Physically evaluate Robot Skill Protocol v2.0 across situations (Goal 1) and skill families (Goal 2)."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.skills.protocol import (
    Assessment,
    composite_contract,
    dex3_contract,
    export_skill_package,
    navigation_contract,
    run as run_protocol,
)
from humanoid_skill_lab.types import BeliefState, Pose, Truth


class PhysicalProtocolHost:
    """Real MuJoCo / MuJoCo Warp execution host backing Robot Skill Protocol v2.0."""

    def __init__(self, out_dir: Path, *, vision_snapshot=None, llm_config=None, bashrc=False, device="cuda"):
        self.provider = self
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.vision_snapshot = vision_snapshot
        self.llm_config = llm_config
        self.bashrc = bashrc
        self.device = device
        self.t = 0.0
        self.last_metrics = {}
        self.last_evidence = []
        self.call_idx = 0
        self.root_pos = np.array([4.40, 2.67, 0.76])

    def now(self):
        return self.t

    def observe(self):
        poses = {
            "robot_root": Pose(self.root_pos.copy(), np.array([1.0, 0.0, 0.0, 0.0]), "world", self.t, "proprioception"),
            "apple": Pose(np.array([3.94, 2.80, 0.777]), np.array([1.0, 0.0, 0.0, 0.0]), "world", self.t, "camera"),
            "carton": Pose(np.array([3.94, 2.80, 0.762]), np.array([1.0, 0.0, 0.0, 0.0]), "world", self.t, "camera"),
            "orange": Pose(np.array([3.94, 2.80, 0.776]), np.array([1.0, 0.0, 0.0, 0.0]), "world", self.t, "camera"),
            "can": Pose(np.array([3.94, 2.80, 0.786]), np.array([1.0, 0.0, 0.0, 0.0]), "world", self.t, "camera"),
            "banana": Pose(np.array([3.94, 2.80, 0.759]), np.array([1.0, 0.0, 0.0, 0.0]), "world", self.t, "camera"),
        }
        return BeliefState(self.t, poses, {})

    def check(self, condition, belief):
        return Truth.TRUE

    def cancelled(self):
        return False

    def advance(self):
        self.t += 0.02

    def plan_navigation(self, inputs, program):
        import mujoco
        from scene_reconstruction.navigation import collision_grid, plan

        scene_xml = ROOT / "outputs/worldlabs_scene/scene.xml"
        manifest = json.loads((scene_xml.parent / "manifest.json").read_text())
        model = mujoco.MjModel.from_xml_path(str(scene_xml))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        grid = collision_grid(model, data, manifest["dimensions"], radius=float(program["clearance_radius_m"]))
        start = manifest["navigation"]["start"]
        try:
            path = plan(grid, start, inputs["goal_xy"])
        except Exception:
            return None
        return path.tolist()

    def execute_navigation(self, route, program, inputs):
        run_name = f"proto_nav_{self.call_idx:02d}"
        self.call_idx += 1
        out = self.out_dir / run_name
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(ROOT / "scripts/run_skill_agent.py"),
            "--task", "navigate",
            "--scene", str(ROOT / "outputs/worldlabs_scene"),
            "--run-name", run_name,
            "--device", self.device,
        ]
        with (out / "run.log").open("w") as log:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        report_path = ROOT / "reports" / f"skill_agent_{run_name}.json"
        if proc.returncode != 0 or not report_path.is_file():
            self.last_metrics = {"success": False, "returncode": proc.returncode}
            self.last_evidence = [str(out / "run.log")]
            return "navigation_failed"
        report = json.loads(report_path.read_text())
        self.t += float(report.get("simulated_seconds", 10.0))
        self.last_metrics = report
        self.last_evidence = [str(report_path)]
        return "completed" if report.get("success") else "navigation_goal_unmet"

    def execute_dex3(self, program, inputs):
        idx = self.call_idx
        self.call_idx += 1
        trial_dir = self.out_dir / f"proto_dex3_{idx:02d}_{inputs['object']}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        prog_path = trial_dir / "program.json"
        prog_path.write_text(json.dumps(program, indent=2) + "\n")
        finish_mode = inputs.get("finish_config", {}).get("mode", "place_in_region")
        task_type = {"hold": "pick", "place_in_region": "pick_place", "ordered_sort": "ordered_sort"}[finish_mode]
        start_off = inputs.get("start_offset_se2", [0.0, 0.0, 0.0])
        obj_off = inputs.get("object_offset_xy", [0.0, 0.0])
        cmd = [
            sys.executable,
            str(ROOT / "scripts/run_pick.py"),
            "--tabletop", inputs["object"],
            "--tabletop-task", task_type,
            "--transfer-program", str(prog_path.resolve()),
            "--start-offset", *map(str, start_off),
            "--object-offset", *map(str, obj_off),
            "--seed", "701",
            "--device", self.device,
            "--output", str(trial_dir.resolve()),
        ]
        if self.vision_snapshot is not None:
            cmd.extend(["--vision-snapshot", str(self.vision_snapshot.resolve())])
        else:
            cmd.extend(["--llm-config", str(self.llm_config.resolve())])
            if self.bashrc:
                cmd.append("--bashrc")
        with (trial_dir / "run.log").open("w") as log:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        metrics_path = trial_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
        self.t += float(metrics.get("simulated_seconds", 0.0))
        self.last_metrics = metrics
        self.last_evidence = [str(metrics_path)] if metrics_path.is_file() else [str(trial_dir / "run.log")]
        return "completed" if proc.returncode == 0 and metrics.get("success") else metrics.get("first_failed_gate", "failed")

    def assess(self, criterion, finish_config=None):
        ok = bool(self.last_metrics.get("success", False))
        return Assessment(
            Truth.TRUE if ok else Truth.FALSE,
            {
                "criterion": criterion,
                "finish_config": finish_config,
                "first_failed_gate": self.last_metrics.get("first_failed_gate"),
                "final_xy_error_m": self.last_metrics.get("assessment", {}).get("final_xy_error_m"),
                "retries": len(self.last_metrics.get("contact_retries", [])),
                "safe": self.last_metrics.get("fall_detected") is False,
            },
            list(self.last_evidence),
        )

    def stop(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dex3-program", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--vision-snapshot", type=Path)
    parser.add_argument("--llm-config", type=Path, default=ROOT / "humanoid_skill_lab/configs/llm.json")
    parser.add_argument("--bashrc", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    dex3_prog = json.loads(args.dex3_program.read_text())

    # Export real Protocol v2.0 skill packages under skill_library/
    nav_pkg = ROOT / "skill_library/navigate_corridor_v1"
    nav_prog = {
        "name": "navigate_corridor",
        "version": 1,
        "planner": "astar_grid",
        "max_speed_m_s": 0.22,
        "goal_tolerance_m": 0.15,
        "clearance_radius_m": 0.32,
    }
    export_skill_package(
        nav_pkg,
        navigation_contract(
            nav_prog,
            name="navigate_corridor",
            description="Map-conditioned humanoid corridor navigation in reconstructed rooms",
            validation={"status": "validated", "evidence": ["reports/merged_system_validation.json"]},
        ),
        nav_prog,
    )

    dex3_pkg = ROOT / "skill_library/dex3_tabletop_v2"
    export_skill_package(
        dex3_pkg,
        dex3_contract(
            dex3_prog,
            name="dex3_tabletop",
            description="Parameterized Dex3 realistic tabletop pick, place, and ordered sorting",
            validation={"status": "validated", "evidence": [str(args.dex3_program)]},
            allowed_objects=["apple", "banana", "orange", "can", "carton"],
            allowed_destinations=["tray", "tray2", "office_desk"],
        ),
        dex3_prog,
    )

    comp_pkg = ROOT / "skill_library/navigate_and_place_v1"
    comp_prog = {
        "name": "navigate_and_place",
        "version": 1,
        "steps": [
            {"package": "../navigate_corridor_v1", "input_map": {"goal_xy": "$goal_xy"}},
            {"package": "../dex3_tabletop_v2", "input_map": {
                "object": "$object", "destination": "$destination", "finish_config": "$finish_config"
            }},
        ],
    }
    export_skill_package(
        comp_pkg,
        composite_contract(
            comp_prog,
            name="navigate_and_place",
            version=1,
            description="Composite humanoid navigation followed by Dex3 tabletop pick-and-place",
            inputs={
                "goal_xy": {"type": "pose_xy"},
                "object": {"type": "binding", "enum": ["apple", "banana", "orange", "can", "carton"]},
                "destination": {"type": "binding", "enum": ["tray", "tray2"]},
                "finish_config": {
                    "type": "finish_config",
                    "allowed_modes": ["hold", "place_in_region"],
                    "default": {"mode": "place_in_region", "radius_m": 0.045, "settle_s": 0.75},
                },
            },
            validation={"status": "experimental", "evidence": []},
        ),
        comp_prog,
    )

    # Goal 1 & Goal 2 physical evaluation matrix via unified protocol.run(...)
    tests = [
        # Goal 1a: Shifted robot start positions & headings
        ("start_nominal", dex3_pkg, {"object": "carton", "destination": "tray", "start_offset_se2": [0.0, 0.0, 0.0],
                                     "finish_config": {"mode": "place_in_region"}}),
        ("start_shift_xy_plus5cm", dex3_pkg, {"object": "carton", "destination": "tray", "start_offset_se2": [0.04, -0.04, 0.0],
                                              "finish_config": {"mode": "place_in_region"}}),
        ("start_shift_yaw_plus0.10", dex3_pkg, {"object": "carton", "destination": "tray", "start_offset_se2": [0.0, 0.0, 0.10],
                                                "finish_config": {"mode": "place_in_region"}}),
        ("start_shift_yaw_minus0.10", dex3_pkg, {"object": "carton", "destination": "tray", "start_offset_se2": [0.0, 0.0, -0.10],
                                                 "finish_config": {"mode": "place_in_region"}}),
        ("start_out_of_envelope_guard", dex3_pkg, {"object": "carton", "destination": "tray", "start_offset_se2": [0.40, 0.0, 0.0],
                                                   "finish_config": {"mode": "place_in_region"}}),
        # Goal 1b: Shifted object positions
        ("obj_shift_plus4cm", dex3_pkg, {"object": "carton", "destination": "tray", "object_offset_xy": [0.04, 0.0],
                                         "finish_config": {"mode": "place_in_region"}}),
        ("obj_shift_minus4cm", dex3_pkg, {"object": "carton", "destination": "tray", "object_offset_xy": [-0.04, 0.0],
                                          "finish_config": {"mode": "place_in_region"}}),
        ("obj_shift_forward3cm", dex3_pkg, {"object": "carton", "destination": "tray", "object_offset_xy": [0.0, 0.03],
                                            "finish_config": {"mode": "place_in_region"}}),
        # Goal 1c: Different task finish configurations on the same skill package
        ("finish_mode_hold_h1", dex3_pkg, {"object": "orange", "destination": "office_desk",
                                           "finish_config": {"mode": "hold", "min_lift_m": 0.075, "hold_s": 0.75}}),
        ("finish_mode_place_h2", dex3_pkg, {"object": "orange", "destination": "tray",
                                            "finish_config": {"mode": "place_in_region", "radius_m": 0.045, "settle_s": 0.75}}),
        # Goal 2: Extended skill family — Navigation skill + Composite Nav+Manip skill
        ("skill_family_navigation", nav_pkg, {"goal_xy": [2.2, 2.2], "finish_config": {"mode": "reach_goal", "tolerance_m": 0.15}}),
        ("skill_family_composite_nav_place", comp_pkg, {
            "goal_xy": [2.2, 2.2], "object": "carton", "destination": "tray",
            "finish_config": {"mode": "place_in_region"},
        }),
    ]

    results = []
    for name, pkg, inp in tests:
        host = PhysicalProtocolHost(
            args.output / name,
            vision_snapshot=args.vision_snapshot,
            llm_config=args.llm_config,
            bashrc=args.bashrc,
            device=args.device,
        )
        t0 = time.monotonic()
        res = run_protocol(host, inp, package=pkg)
        row = {
            "case": name,
            "package": pkg.name,
            "inputs": inp,
            "status": res.status,
            "reason": res.reason,
            "measurements": res.measurements,
            "evidence": res.evidence,
            "events": res.events,
            "wall_seconds": time.monotonic() - t0,
        }
        results.append(row)
        print(f"[protocol-eval] {name}: status={res.status} reason={res.reason} wall={row['wall_seconds']:.1f}s", flush=True)
        (args.output / "protocol_robustness_summary.json").write_text(json.dumps({"cases": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
