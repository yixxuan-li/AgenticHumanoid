"""Live GPT exploration on independent seeded splits, then frozen evaluation."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL","egl")
os.environ.setdefault("EGL_PLATFORM","surfaceless")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from humanoid_skill_lab.exploration.curriculum import adapt_program,compose_subtasks,generate_cases
from humanoid_skill_lab.exploration.promotion import Registry
from humanoid_skill_lab.provenance import canonical_hash
from humanoid_skill_lab.exploration.experiment import Experiment,frozen_evaluate
from humanoid_skill_lab.skills.schema import load
from humanoid_skill_lab.runner import write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--horizons",type=int,nargs="+",default=[1,2,3])
    parser.add_argument("--rounds",type=int,default=2)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--bashrc",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    initial=load(ROOT/"skill_library/push_camera_20261124/skill.json")
    llm=json.loads((ROOT/"humanoid_skill_lab/configs/llm.json").read_text())
    llm.update(max_output_tokens=12000,timeout_seconds=180)
    write_json(args.output/"llm.json",llm)
    summaries=[]
    component=adapt_program(initial,"goal_snapshot",1)
    for horizon in args.horizons:
        folder=args.output/f"horizon_{horizon}"
        if (folder/"evaluation/summary.json").exists():
            summaries.append(json.loads((folder/"evaluation/summary.json").read_text()));continue
        folder.mkdir(exist_ok=True)
        config=dict(ablation="joint",rounds=args.rounds,max_api_calls=args.rounds,max_tokens=500000,
                    max_episodes=4+args.rounds*12,minimum_validation_episodes=4,observation_mode="onboard_vision",
                    episode_seconds=22*horizon,
                    task_description=f"Move the red known upright box/cylinder through {horizon} ordered target regions: "+
                    ("cyan waypoint_1, " if horizon>=2 else "")+("magenta waypoint_2, " if horizon==3 else "")+
                    "then green target. Full object footprint must enter each region for at least 0.2s in order; final goal and hand clearance >=10cm must persist 1s. No falls, robot-table collisions or distractor displacement >2cm. Robot start is independent of workcell. Snapshot estimates can become inaccurate after contact: reobserve between subtasks; do not use oracle state.")
        for split,seed,n in [("development",5100,4),("validation",6100,4),("test",7100,6)]:
            cases=[c for c in generate_cases(seed,80,split) if c["horizon"]==horizon][:n]
            config[split]=[{k:v for k,v in c["config"].items() if k not in {"seconds","mode","split","observation_mode"}} for c in cases]
        write_json(folder/"experiment.json",config)
        if (args.output/"horizon_1/exploration/summary.json").exists():
            _, pair=Registry(args.output/"horizon_1/exploration/registry").current()
            component=pair["skill"]
        program=compose_subtasks(component,horizon)
        write_json(folder/"transfer.json",dict(source="selected single-goal development/validation registry; no test feedback",
                                             component_sha256=canonical_hash(component),horizon=horizon))
        program["name"]=f"push_ordered_{horizon}"
        program["version"]=1
        write_json(folder/"initial_skill.json",program)
        if (folder/"exploration").exists():
            raise FileExistsError("Incomplete exploration exists; inspect before restarting live API calls")
        print("EXPLORE",horizon,flush=True)
        result=Experiment(config,folder/"exploration",args.device,video=False).execute(program,args.output/"llm.json",args.bashrc)
        write_json(folder/"exploration_summary.json",result)
        frozen=frozen_evaluate(folder/"exploration/registry",config,folder/"evaluation",args.device,video=False)
        summaries.append(dict(horizon=horizon,exploration=result,evaluation=frozen))
        write_json(args.output/"summary.json",dict(results=summaries,used_test_for_tuning=False))
        print("EVALUATED",horizon,frozen["successes"],"/",frozen["episodes"],flush=True)


if __name__=="__main__":main()
