"""Annotate recorded rollouts with full-pose initial penetrations; keep scores."""
import argparse
import json
from pathlib import Path
import sys
import mujoco
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from humanoid_skill_lab.provenance import digest


def main():
    p=argparse.ArgumentParser();p.add_argument("--runs",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    summary=json.loads((a.runs/"summary.json").read_text())
    if summary["status"]!="completed":raise ValueError("Finish rollouts before auditing")
    rows=[]
    for task in ['stand','reach','height']:
        for i in range(3):
            folder=a.runs/f"{task}_{i}"
            if not (folder/"robot_states.npz").exists():continue
            model=mujoco.MjModel.from_xml_path(str(folder/"scene.xml"));data=mujoco.MjData(model)
            states=np.load(folder/"robot_states.npz")
            if not len(states["qpos_qvel"]):continue
            data.qpos[:]=states["qpos_qvel"][0,:model.nq];mujoco.mj_forward(model,data)
            contacts=[]
            for c in data.contact:
                names=[model.body(int(model.geom_bodyid[g])).name for g in [c.geom1,c.geom2]]
                if c.dist < -.008 and names[0].startswith('env_') != names[1].startswith('env_'):
                    contacts.append(dict(bodies=names,depth_m=float(-c.dist)))
            row=dict(case=folder.name,initial_collision_free=not contacts,initial_penetrations_over_8mm=contacts,
                     recorded_state_sha256=digest(folder/"robot_states.npz"),original_metrics_sha256=digest(folder/"metrics.json"))
            rows.append(row)
    report=dict(rows=rows,initially_valid=sum(r["initial_collision_free"] for r in rows),cases=len(rows),
                method="Recompute contacts at the exact recorded initial qpos; original episode outcomes are unchanged",
                limitations=["A collision-free initial pose does not guarantee a collision-free motion path.","All tests use assigned static proxy geometry, not a real robot."])
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=="__main__":main()
