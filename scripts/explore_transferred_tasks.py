"""Explore longer tasks initialized from a selected single-goal contact skill."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('EGL_PLATFORM','surfaceless')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from humanoid_skill_lab.exploration.curriculum import generate_cases,transferred_ordered_program
from humanoid_skill_lab.exploration.promotion import Registry
from humanoid_skill_lab.exploration.experiment import Experiment,frozen_evaluate
from humanoid_skill_lab.provenance import canonical_hash
from humanoid_skill_lab.runner import write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--component-registry',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--bashrc',action='store_true');p.add_argument('--rounds',type=int,default=2);p.add_argument('--horizons',type=int,nargs='+',choices=[2,3],default=[2,3]);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    snapshot,pair=Registry(a.component_registry).current();component=pair['skill']
    write_json(a.output/'component.json',dict(snapshot=snapshot,skill=component,source=str(a.component_registry),test_feedback_used=False))
    llm=json.loads((ROOT/'humanoid_skill_lab/configs/llm.json').read_text());llm.update(max_output_tokens=14000,timeout_seconds=180)
    write_json(a.output/'llm.json',llm);summaries=[]
    for horizon in a.horizons:
        folder=a.output/f'horizon_{horizon}';folder.mkdir()
        program=transferred_ordered_program(component,horizon);write_json(folder/'initial_skill.json',program)
        config=dict(ablation='joint',rounds=a.rounds,max_api_calls=a.rounds,max_tokens=1000000,max_episodes=4+a.rounds*10,
                    minimum_validation_episodes=4,observation_mode='onboard_vision',episode_seconds=22*horizon+10,
                    dataset_revision='shape_schedule_independent_of_horizon_v2',
                    task_description=f'Push the known red upright object through {horizon} ordered regions: '+('cyan waypoint_1, ' if horizon>=2 else '')+('magenta waypoint_2, ' if horizon==3 else '')+'then green target. Entire footprint must remain in each region at least 0.2s in order; final region and >=10cm hand clearance must hold 1s. Continuous physics, no resets. No falls, forbidden table/body contacts or >2cm distractor motion. The initializer transfers a selected single-goal contact sequence and authors small root advances to test reachability; the advances and composition are unvalidated. Reobserve object/next goal after any body movement. Use only declared sensing, motion and finite recovery tools; no oracle poses.')
        for split,seed,n in [('development',25100,3),('validation',26100,4),('test',27100,6)]:
            cases=[c for c in generate_cases(seed,80,split,independent_shapes=True) if c['horizon']==horizon][:n]
            config[split]=[{k:v for k,v in c['config'].items() if k not in {'seconds','mode','split','observation_mode'}} for c in cases]
        write_json(folder/'experiment.json',config)
        write_json(folder/'transfer.json',dict(component_snapshot=snapshot,component_sha256=canonical_hash(component),
                                             added_root_reference_advances_m=[.1*i for i in range(1,horizon)],
                                             initializer_status='authored_unvalidated_transfer',used_test_for_tuning=False))
        print('TRANSFER EXPLORE',horizon,flush=True)
        exploration=Experiment(config,folder/'exploration',video=False).execute(program,a.output/'llm.json',a.bashrc)
        evaluation=frozen_evaluate(folder/'exploration/registry',config,folder/'evaluation',video=False)
        summaries.append(dict(horizon=horizon,exploration=exploration,evaluation=evaluation))
        write_json(a.output/'summary.json',dict(results=summaries,used_test_for_tuning=False))
        print('TRANSFER EVALUATED',horizon,evaluation['successes'],'/',evaluation['episodes'],flush=True)


if __name__=='__main__':main()
