"""Resumable paired representation diagnostics and randomized task rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL","egl")
os.environ.setdefault("EGL_PLATFORM","surfaceless")
for name in tuple(os.environ):
    if any(t in name.upper() for t in ["API_KEY","API_TOKEN","AUTH_TOKEN"]):os.environ.pop(name,None)
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from humanoid_skill_lab.exploration.curriculum import adapt_program, generate_cases, representation_cases
from humanoid_skill_lab.skills.schema import load
from humanoid_skill_lab.provenance import canonical_hash
from humanoid_skill_lab.runner import run_episode,write_json
from evaluate_scene_positions import preflight


def execute_job(job, *, output, device, video):
    name = job["id"]
    saved = output / (name + "_result.json")
    identity = canonical_hash(job)
    if saved.exists():
        row = json.loads(saved.read_text())
        if row["job_sha256"] != identity:
            raise ValueError("Resume result has different job identity")
        return row
    print("START", name, flush=True)
    row = dict(id=name, representation=job["representation"], case=job["case"]["id"],
               horizon=job["case"]["horizon"], axis=job["case"].get("axis", "randomized"),
               job_sha256=identity, physics_executed=False, success=False)
    try:
        audit = preflight(job["case"]["config"], output / (name + "_preflight"))
        row["preflight"] = audit
        if audit["status"] == "ready":
            row["metrics"] = run_episode(job["program"], job["case"]["config"], output / name, device, video)
            row.update(status="executed", physics_executed=True, success=row["metrics"]["success"])
        else:
            row["status"] = audit["status"]
    except Exception as error:
        row.update(status="execution_error", error_type=type(error).__name__, error=str(error))
    write_json(saved, row)
    print("DONE", name, row["status"], row["success"], flush=True)
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--skill",type=Path,default=ROOT/"skill_library/push_camera_20261124/skill.json")
    p.add_argument("--mode",choices=["audit","curriculum"],default="audit")
    p.add_argument("--object-only", action="store_true",
                   help="Use an audit that changes only object placement while robot and goal stay fixed")
    p.add_argument("--representations",nargs="+",default=["world","episode","goal_live","goal_snapshot"])
    p.add_argument("--split",choices=["development","validation","test"],default="development")
    p.add_argument("--seed",type=int,default=5100)
    p.add_argument("--count",type=int,default=12)
    p.add_argument("--independent-shapes",action="store_true",help="Balance all six geometries within each horizon")
    p.add_argument("--independent-distractors",action="store_true",help="Sample distractor count independently of horizon")
    p.add_argument("--horizon",type=int,choices=[1,2,3])
    p.add_argument("--seconds",type=float,help="Common episode deadline, e.g. the selected package's declared 35 seconds")
    p.add_argument("--device",default="cuda")
    p.add_argument("--workers", type=int, default=1, help="Independent rollout processes")
    p.add_argument("--video",action="store_true")
    p.add_argument("--scene",type=Path)
    p.add_argument("--placement",type=float,nargs=3,metavar=("X","Y","YAW"))
    a=p.parse_args()
    if a.object_only and a.mode != "audit":
        p.error("--object-only requires audit mode")
    if a.workers < 1:
        p.error("--workers must be positive")
    if a.seconds is not None and not 0<a.seconds<=240:p.error("Episode deadline must be in (0,240] seconds")
    a.output.mkdir(parents=True,exist_ok=True)
    original=load(a.skill)
    cases=representation_cases() if a.mode=="audit" else generate_cases(a.seed,a.count,a.split,
            independent_shapes=a.independent_shapes,independent_distractors=a.independent_distractors)
    if a.object_only:
        nominal = cases[0]
        cases = []
        for name, offset in [("nominal", (0., 0.)), ("closer", (-.025, 0.)),
                             ("farther", (.025, 0.)), ("left", (0., .035)),
                             ("right", (0., -.035))]:
            case = deepcopy(nominal)
            case.update(id="object_only_" + name, axis="object_only")
            task = case["config"]["task_scene"]
            task["object_xy"] = [position + delta for position, delta in zip(task["object_xy"], offset)]
            cases.append(case)
    if a.horizon:
        cases=[case for case in cases if case["horizon"]==a.horizon]
    if a.seconds is not None:
        for case in cases:case['config']['seconds']=a.seconds
    if a.scene:
        if not a.placement:p.error("Scene evaluation requires an explicit collision-screened placement")
        import numpy as np
        from scipy.spatial.transform import Rotation
        for case in cases:
            cfg=case["config"];task=cfg["task_scene"]
            local_robot=(Rotation.from_euler("z",-task["workcell_yaw"]).apply(np.r_[np.asarray(task["robot_position"][:2])-task["workcell_position"][:2],0.]))
            heading=task["yaw"]-task["workcell_yaw"]
            x,y,yaw=a.placement
            task["workcell_position"]=[x,y,0.];task["workcell_yaw"]=yaw
            task["robot_position"]=[*(np.array([x,y])+Rotation.from_euler("z",yaw).apply(local_robot)[:2]).tolist(),.76]
            task["yaw"]=yaw+heading;cfg["scene_directory"]=str(a.scene.resolve())
    jobs=[]
    for case in cases:
        for representation in a.representations:
            program=adapt_program(original,representation,case["horizon"])
            jobs.append(dict(id=case["id"]+"_"+representation,case=case,representation=representation,program=program))
    suite=dict(mode=a.mode,seed=a.seed,split=a.split,source_skill_sha256=canonical_hash(original),jobs=jobs)
    path=a.output/"suite.json"
    if path.exists() and json.loads(path.read_text())!=suite:raise ValueError("Resume suite differs from saved suite")
    if not path.exists():write_json(path,suite)
    results=[]
    def record(row):
        results.append(row)
        groups={}
        for r in results:
            group=groups.setdefault(r["representation"],dict(cases=0,executed=0,successes=0,blocked=0,errors=0))
            group["cases"]+=1;group["executed"]+=int(r["physics_executed"]);group["successes"]+=int(r["success"])
            group["blocked"]+=int(r["status"].startswith("blocked"));group["errors"]+=int(r["status"]=="execution_error")
        summary=dict(status="completed" if len(results)==len(jobs) else "running",planned=len(jobs),completed=len(results),
                     groups=groups,results=results,used_for_tuning=a.split!="test",gpt_calls=0,
                     task_scope="Authored tabletop push and ordered same-object goals; no grasping or household-task claim")
        write_json(a.output/"summary.json",summary)
        return summary

    run = partial(execute_job, output=a.output, device=a.device, video=a.video)
    if a.workers == 1:
        rows = map(run, jobs)
        for row in rows:
            summary = record(row)
    else:
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for row in pool.map(run, jobs):
                summary = record(row)
    if results:
        print(json.dumps(summary["groups"],indent=2),flush=True)


if __name__=="__main__":main()
