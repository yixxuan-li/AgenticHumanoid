"""Screen added workcells against room colliders and observed floor coverage."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import mujoco
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scene_reconstruction.navigation import collision_grid
from scene_reconstruction.provenance import scene_fingerprint


def main():
    p=argparse.ArgumentParser();p.add_argument("--scene",type=Path,required=True);p.add_argument("--workspace",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    mf=json.loads((a.scene/"manifest.json").read_text())
    m=mujoco.MjModel.from_xml_path(str(a.scene/"scene.xml"));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    grid=collision_grid(m,d,mf["dimensions"],resolution=.04,radius=0.)
    transform=mf["worldlabs_native_to_sim"]
    native=np.load(a.workspace/"posed_points.npz")["points"]
    points=transform["scale"]*(native@np.asarray(transform["rotation"]).T-[0,0,transform["floor_y"]])
    points[:,:2]+=transform["translation_xy"]
    floor=points[np.abs(points[:,2])<.04,:2]
    if len(floor)<30:raise ValueError("Too little observed floor coverage")
    tree=cKDTree(floor)
    # Sample an envelope around independent starts plus the full authored table.
    foot=np.array([(x,y) for x in np.arange(-.40,.41,.08) for y in np.arange(-.36,.37,.08) if x*x+y*y<=.4**2])
    table=np.array([(x,y) for x in np.arange(.35,.96,.08) for y in np.arange(-.43,.44,.08)])
    local=np.concatenate([foot,table])
    yx=np.argwhere(grid["blocked"]==0)[::4]
    ready=[]
    for y,x in yx:
        origin=np.array([x,y])*grid["resolution"]
        if tree.query(origin)[0]>.20:continue
        for yaw in np.arange(0,2*np.pi,np.pi/4):
            rot=Rotation.from_euler("z",yaw).as_matrix()[:2,:2]
            world=local@rot.T+origin
            ij=np.rint(world/grid["resolution"]).astype(int)
            if np.any(ij<0) or np.any(ij[:,0]>=grid["blocked"].shape[1]) or np.any(ij[:,1]>=grid["blocked"].shape[0]):continue
            if grid["blocked"][ij[:,1],ij[:,0]].any():continue
            distances=tree.query(foot@rot.T+origin)[0]
            if np.quantile(distances,.9)>.25:continue
            clearance=float(grid["clearance"][y,x])
            ready.append(dict(position=[*origin.tolist(),.76],yaw=float(yaw),clearance_m=clearance,
                              floor_distance_p90_m=float(np.quantile(distances,.9))))
    ready.sort(key=lambda r:(r["floor_distance_p90_m"],-r["clearance_m"]))
    selected=[]
    for candidate in ready:
        if all(np.linalg.norm(np.asarray(candidate["position"][:2])-np.asarray(previous["position"][:2]))>.6 for previous in selected):
            selected.append(candidate)
        if len(selected)==3:break
    report=dict(scene_fingerprint=scene_fingerprint(a.scene)["sha256"],candidates=len(ready),selected=selected,
                status="ready" if selected else "blocked_no_observed_clear_workcell",
                physics_executed=False,screen="0.4m robot envelope + full authored table footprint against 1.4m occupancy; observed floor support within 0.25m for 90% of robot envelope",
                limitations=["2D screen must be followed by actual robot/prop preflight and dynamics.","Static furniture remains fixed and approximate."])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
