"""Paired validation on the final source stack, then one frozen test pass."""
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
from humanoid_skill_lab.exploration.promotion import Registry,compare
from humanoid_skill_lab.exploration.experiment import frozen_evaluate
from humanoid_skill_lab.provenance import canonical_hash,source_hashes


def main():
    p=argparse.ArgumentParser();p.add_argument("--study",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if not (a.study/"exploration/summary.json").exists():raise ValueError("Complete exploration before final-stack selection")
    a.output.mkdir(parents=True,exist_ok=False)
    config=json.loads((a.study/"experiment.json").read_text())
    initial=json.loads((a.study/"initial_skill.json").read_text())
    _,candidate=Registry(a.study/"exploration/registry").current()
    write_json(a.output/"experiment.json",config);write_json(a.output/"source_hashes.json",source_hashes())
    reports={}
    for label,program,knowledge in [("initial",initial,{"rules":[]}),("candidate",candidate["skill"],candidate["knowledge"])]:
        rows=[]
        for i,item in enumerate(config["validation"]):
            cfg={**item,"split":"validation","knowledge":knowledge,"observation_mode":config["observation_mode"],"seconds":config["episode_seconds"],"mode":2}
            row=run_episode(program,cfg,a.output/f"{label}_validation_{i:02d}",video=False)
            row["configuration_sha256"]=canonical_hash({k:v for k,v in cfg.items() if k!='knowledge'})
            write_json(a.output/f"{label}_validation_{i:02d}/metrics.json",row);rows.append(row)
            print(label,i,row["success"],flush=True)
        reports[label]=rows
    decision=compare(reports["candidate"],reports["initial"],config["minimum_validation_episodes"])
    registry=Registry(a.output/"registry")
    registry.commit(initial,{"rules":[]},{"reason":"initial_unvalidated_baseline"},initial=True)
    if decision["accepted"]:registry.commit(candidate["skill"],candidate["knowledge"],decision)
    snapshot,pair=registry.current()
    report=dict(status="validation_completed",decision=decision,selected_snapshot=snapshot,
                selected_skill_sha256=canonical_hash(pair["skill"]),reports=reports,new_api_calls=0,
                selection_uses_frozen_test=False,source_note="Fresh process after source freeze; historical cached-module runs remain separate")
    write_json(a.output/"validation_report.json",report)
    evaluation=frozen_evaluate(a.output/"registry",config,a.output/"evaluation",video=False)
    write_json(a.output/"summary.json",dict(validation=report,evaluation=evaluation,new_api_calls=0,used_test_for_tuning=False))
    print("FINAL STACK",decision,evaluation["successes"],"/",evaluation["episodes"],flush=True)


if __name__=="__main__":main()
