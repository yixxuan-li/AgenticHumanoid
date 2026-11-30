"""Follow-up exploration on fresh splits after observing missing-view failures."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("MUJOCO_GL","egl");os.environ.setdefault("EGL_PLATFORM","surfaceless")
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from humanoid_skill_lab.exploration.curriculum import active_perception_program,generate_cases
from humanoid_skill_lab.exploration.experiment import Experiment,frozen_evaluate
from humanoid_skill_lab.skills.schema import load
from humanoid_skill_lab.runner import write_json


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--prior",type=Path,required=True);p.add_argument("--bashrc",action="store_true");p.add_argument("--rounds",type=int,default=4);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    program=active_perception_program(load(ROOT/"skill_library/push_camera_20261124/skill.json"))
    write_json(a.output/"initial_skill.json",program)
    config=dict(ablation="joint",rounds=a.rounds,max_api_calls=a.rounds,max_tokens=700000,
                max_episodes=6+a.rounds*14,minimum_validation_episodes=6,
                observation_mode="onboard_vision",episode_seconds=35,
                task_description="Push the known red upright box/cylinder wholly into the green region, retract hand >=10cm and hold 1s; no falls, table contacts or >2cm distractor disturbance. Initial robot pose is independent of workcell. A tested small root-yaw command is now available for camera scanning; poses_available(object,target) is a fresh-estimate gate. Do not move the hand blindly if initial poses are absent. This is a fresh seeded experiment; do not use any previous frozen-test results.")
    for split,seed,n in [("development",15100,4),("validation",16100,6),("test",17100,12)]:
        cases=[c for c in generate_cases(seed,80,split) if c["horizon"]==1][:n]
        config[split]=[{k:v for k,v in c["config"].items() if k not in {"seconds","mode","split","observation_mode"}} for c in cases]
    prior=json.loads(a.prior.read_text())
    config["prior_development_feedback"]=[{"source":"previous development and validation history only; frozen tests excluded",
                                            "previous_experiments":prior["history"],
                                            "interface_correction":"success_when must be one condition STRING; a singleton list is invalid",
                                            "new_control_probe":"Authored 0.30rad root turn physically tracked 0.285rad, final orientation error 0.018rad, no forbidden contact; this does not establish manipulation success"}]
    llm=json.loads((ROOT/"humanoid_skill_lab/configs/llm.json").read_text());llm.update(max_output_tokens=12000,timeout_seconds=180)
    write_json(a.output/"llm.json",llm);write_json(a.output/"experiment.json",config)
    result=Experiment(config,a.output/"exploration",video=False).execute(program,a.output/"llm.json",a.bashrc)
    write_json(a.output/"exploration_summary.json",result)
    evaluation=frozen_evaluate(a.output/"exploration/registry",config,a.output/"evaluation",video=False)
    write_json(a.output/"summary.json",dict(exploration=result,evaluation=evaluation,used_test_for_tuning=False))
    print("Active perception study",evaluation["successes"],"/",evaluation["episodes"],flush=True)


if __name__=="__main__":main()
