"""Measure standing, reaching and body-height control under independent starts."""
import argparse
import json
import os
from pathlib import Path
import sys
from copy import deepcopy

os.environ.setdefault("MUJOCO_GL","egl");os.environ.setdefault("EGL_PLATFORM","surfaceless")
for name in tuple(os.environ):
    if any(t in name.upper() for t in ["API_KEY","API_TOKEN","AUTH_TOKEN"]):os.environ.pop(name,None)
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from humanoid_skill_lab.exploration.curriculum import generate_cases
from humanoid_skill_lab.skills.schema import load
from humanoid_skill_lab.runner import run_episode,write_json
from humanoid_skill_lab.provenance import canonical_hash
from evaluate_scene_positions import preflight


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--count",type=int,default=8);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    results=[]
    cases=generate_cases(8100,a.count,"control_test")
    for task,filename,seconds in [("stand","stand",8),("reach","reach",10),("height","body_height",14)]:
        program=load(ROOT/f"humanoid_skill_lab/configs/{filename}.json")
        program["frame"]="episode"
        for i,case in enumerate(cases):
            name=f"{task}_{i:02d}";saved=a.output/(name+"_result.json")
            config=deepcopy(case["config"]);config.update(seconds=seconds)
            config["task_scene"]["waypoints"]=[]
            config["task_scene"]["target_xy"]=[.60,-.18]
            identity=canonical_hash(dict(program=program,config=config,probe=task))
            if saved.exists():
                row=json.loads(saved.read_text())
                if row["identity"]!=identity:raise ValueError("Resume identity mismatch")
            else:
                row=dict(task=task,id=name,identity=identity,config=config,physics_executed=False,success=False)
                try:
                    audit=preflight(config,a.output/(name+"_preflight"));row["preflight"]=audit
                    if audit["status"]=="ready":
                        row["metrics"]=run_episode(program,config,a.output/name,video=False,probe=task)
                        row.update(status="executed",physics_executed=True,success=row["metrics"]["success"])
                    else:row["status"]=audit["status"]
                except Exception as e:row.update(status="execution_error",error_type=type(e).__name__,error=str(e))
                write_json(saved,row)
                print(name,row["status"],row["success"],flush=True)
            results.append(row)
            groups={}
            for r in results:
                g=groups.setdefault(r["task"],dict(cases=0,executed=0,successes=0))
                g["cases"]+=1;g["executed"]+=int(r["physics_executed"]);g["successes"]+=int(r["success"])
            write_json(a.output/"summary.json",dict(status="completed" if len(results)==3*len(cases) else "running",
                                                   groups=groups,results=results,agent_learning=False,
                                                   manipulation_success_claimed=False,used_for_tuning=False))


if __name__=="__main__":main()
