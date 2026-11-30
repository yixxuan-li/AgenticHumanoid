"""Execute bounded navigation stage programs on observed-floor routes."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
for name in tuple(os.environ):
    if any(token in name.upper() for token in ("API_KEY", "API_TOKEN", "AUTH_TOKEN")):
        os.environ.pop(name, None)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from humanoid_skill_lab.integrations.reconstructed_scene import load_scene
from humanoid_skill_lab.provenance import canonical_hash
from humanoid_skill_lab.runner import run_episode, write_json
from humanoid_skill_lab.skills.schema import check
from scene_reconstruction.navigation import collision_grid


def select_routes(scene, points_path):
    manifest = json.loads((scene / "manifest.json").read_text())
    transform = manifest["worldlabs_native_to_sim"]
    native = np.load(points_path)["points"]
    points = transform["scale"] * (native @ np.asarray(transform["rotation"]).T - [0, 0, transform["floor_y"]])
    points[:, :2] += transform["translation_xy"]
    floor = points[np.abs(points[:, 2]) < .07, :2]
    if len(floor) < 30:
        return []
    model = mujoco.MjModel.from_xml_path(str(scene / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    grid = collision_grid(model, data, manifest["dimensions"], resolution=.04, radius=.36)
    floor_tree = cKDTree(floor)
    starts = np.argwhere(~grid["occupied"])[::3, ::-1] * grid["resolution"]
    starts = starts[floor_tree.query(starts)[0] < .15]
    segments = [(0.45, 0., 0.), (.75, 0., .22), (.45, .40, -.22)]
    routes = []
    def clear(samples):
        xy = np.rint(samples / grid["resolution"]).astype(int)
        ny, nx = grid["occupied"].shape
        return (np.all(xy >= 0) and np.all(xy[:, 0] < nx) and np.all(xy[:, 1] < ny)
                and not grid["occupied"][xy[:, 1], xy[:, 0]].any()
                and np.max(floor_tree.query(samples)[0]) < .19)
    for name, (first, lateral, heading_shift) in zip(("near", "far", "turn"), segments, strict=True):
        best = None
        for start in starts:
            if any(np.linalg.norm(start - item["start"]) < .18 for item in routes):
                continue
            for yaw in np.arange(0, 2*np.pi, np.pi/4):
                rotation = Rotation.from_euler("z", yaw).as_matrix()[:2,:2]
                points = np.vstack([start, start + rotation @ [first, 0.]])
                if lateral:
                    points = np.vstack([points, points[-1] + rotation @ [.22, lateral]])
                samples = np.vstack([np.linspace(a, b, 13) for a, b in zip(points[:-1], points[1:])])
                if not clear(samples):
                    continue
                best = {"variant": name, "start": start.tolist(), "yaw": float(yaw + heading_shift),
                        "waypoints": points[1:].tolist()}
                break
            if best:
                break
        if best:
            routes.append(best)
    return routes


def program_for(route):
    rotation = Rotation.from_euler("z", -route["yaw"]).as_matrix()[:2,:2]
    waypoints = (np.asarray(route["waypoints"]) - route["start"]) @ rotation.T
    stages = [{"id":"settle","primitive":"wait","parameters":{"duration":2.},"next":"waypoint_0"}]
    previous = np.zeros(2)
    for i, xy in enumerate(waypoints):
        duration = max(3., float(np.linalg.norm(xy-previous)) * 1.5 / .14)
        stages.append({"id":f"waypoint_{i}", "primitive":"navigate_waypoint",
                       "parameters":{"position":xy.tolist(),"duration":duration},
                       "next":f"waypoint_{i+1}" if i+1<len(waypoints) else "hold"})
        previous = xy
    stages.append({"id":"hold","primitive":"wait","parameters":{"duration":2.}})
    return check({"name":"navigate_screened_route","version":1,"frame":"episode",
                  "stages":stages,"max_transitions":len(stages)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--points", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    context = load_scene(args.scene)
    routes = select_routes(args.scene, args.points)
    results = []
    for i, route in enumerate(routes):
        name = route["variant"]
        program = program_for(route)
        timeout = 24.
        config = {"seed": 69300+i, "split":"test", "mode":0, "seconds":timeout,
                  "observation_mode":"onboard_vision", "scene_directory":context["directory"],
                  "robot_position":[*route["start"], .76], "robot_yaw":route["yaw"],
                  "navigation_waypoints_xy":route["waypoints"]}
        package = args.output / (name + "_package")
        package.mkdir(exist_ok=True)
        contract = {
            "protocol_version":"1.0", "name":program["name"], "skill_version":1,
            "implementation":{"kind":"stage_program","path":"skill.json","schema_version":3,"sha256":canonical_hash(program)},
            "inputs":{}, "execution":{"timeout_s":timeout}, "preconditions":["robot_ready","route_screened"],
            "success_criterion":"ordered_navigation_waypoints_and_terminal_hold"}
        write_json(package/"skill.json",program)
        write_json(package/"skill.contract.json",contract)
        from humanoid_skill_lab.skills.protocol import load_package
        _, program = load_package(package)
        row = {"route":route,"executed":False,"success":False}
        try:
            metrics=run_episode(program,config,args.output/name,args.device,False,probe="navigate")
            row.update(executed=True,success=metrics["success"],metrics=metrics)
        except Exception as error:
            row.update(error=str(error))
        results.append(row)
        print(name,row["executed"],row["success"],flush=True)
    write_json(args.output/"summary.json",{"status":"completed" if routes else "blocked_no_observed_clear_route",
                                          "scene":str(args.scene),"scene_sha256":context["identity"]["sha256"],
                                          "planned_variants":["near","far","turn"],"results":results})


if __name__=="__main__":
    main()
