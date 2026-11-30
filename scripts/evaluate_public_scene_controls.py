"""Control-only rollouts in an unmodified static reconstructed background."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("MUJOCO_GL","egl");os.environ.setdefault("EGL_PLATFORM","surfaceless")
for key in tuple(os.environ):
    if any(t in key.upper() for t in ["API_KEY","API_TOKEN","AUTH_TOKEN"]):os.environ.pop(key,None)
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from humanoid_skill_lab.runner import run_episode,write_json
from humanoid_skill_lab.skills.schema import load
from scene_reconstruction.provenance import scene_fingerprint


def main():
    p=argparse.ArgumentParser();p.add_argument("--scene",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--starts",type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    identity=scene_fingerprint(a.scene)
    mf=json.loads((a.scene/"manifest.json").read_text())
    start=mf["navigation"]["start"]
    starts=([start]+mf["navigation"].get("goals",[])[:2]+[start,start])[:3]
    yaws=[0.,.35,-.35]
    if a.starts:
        screen=json.loads(a.starts.read_text())
        if screen['status']!='ready' or len(screen['selected'])<3:raise ValueError("Need three screened starts")
        starts=[s['position'][:2] for s in screen['selected'][:3]];yaws=[s['yaw'] for s in screen['selected'][:3]]
    results=[]
    for task,filename,seconds in [("stand","stand",8),("reach","reach",10),("height","body_height",14)]:
        program=load(ROOT/f"humanoid_skill_lab/configs/{filename}.json");program["frame"]="episode"
        for i,(position,yaw) in enumerate(zip(starts,yaws)):
            cfg=dict(seed=9500+i,split="scene_test",seconds=seconds,observation_mode="onboard_vision",mode=2,
                     scene_directory=str(a.scene.resolve()),robot_position=[*position,.76],robot_yaw=yaw)
            row=dict(task=task,yaw=yaw,robot_position=[*position,.76],config=cfg,physics_executed=False,success=False)
            try:
                row["metrics"]=run_episode(program,cfg,a.output/f"{task}_{i}",video=i==0,probe=task)
                row.update(status="executed",physics_executed=True,success=row["metrics"]["success"])
            except Exception as error:row.update(status="execution_error",error_type=type(error).__name__,error=str(error))
            results.append(row)
            write_json(a.output/"summary.json",dict(status="completed" if len(results)==9 else "running",results=results,
                                                    physics_episodes=sum(r["physics_executed"] for r in results),successes=sum(r["success"] for r in results),
                                                    source_scene_fingerprint=identity["sha256"],manipulation_validated=False,used_for_tuning=False))
            print(task,yaw,row["status"],row["success"],flush=True)
    if scene_fingerprint(a.scene)!=identity:raise ValueError("Source scene changed during control evaluation")


if __name__=="__main__":main()
