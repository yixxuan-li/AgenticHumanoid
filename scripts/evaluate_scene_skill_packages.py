"""Paired frozen skill tests on three metric scenes under one common deadline."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from humanoid_skill_lab.skills.protocol import load_package
from humanoid_skill_lab.provenance import canonical_hash
from humanoid_skill_lab.exploration.curriculum import adapt_program
from scene_reconstruction.provenance import scene_fingerprint


def main():
    p=argparse.ArgumentParser();p.add_argument('--study-root',type=Path,required=True);p.add_argument('--selected-package',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    contract,selected=load_package(a.selected_package)
    baseline_path=ROOT/'skill_library/push_camera_20261124/skill.json'
    baseline=json.loads(baseline_path.read_text())
    deadline=max(22.,contract['execution']['timeout_s'])
    plan=dict(deadline_s=deadline,seed=34100,selected_sha256=canonical_hash(selected),
              baseline_frame_port_sha256=canonical_hash(adapt_program(baseline,'episode')),scenes=[])
    for name in ['freiburg1_room','freiburg2_desk','freiburg3_long_office_household']:
        cap=a.study_root/name;screen=json.loads((cap/'metric_workcell_screen.json').read_text())
        plan['scenes'].append(dict(name=name,scene=str(cap/'metric_scene'),screen=screen,
                                   scene_fingerprint=scene_fingerprint(cap/'metric_scene')['sha256']))
    destination=a.output/'plan.json'
    if destination.exists() and json.loads(destination.read_text())!=plan:raise ValueError('Resume plan differs')
    destination.write_text(json.dumps(plan,indent=2)+'\n')
    results=[]
    for entry in plan['scenes']:
        if entry['screen']['status']!='ready':
            results.append(dict(scene=entry['name'],status='blocked_no_workcell',physics_executed=False));continue
        place=entry['screen']['selected'][0];placement=[str(place['position'][0]),str(place['position'][1]),str(place['yaw'])]
        for label,skill,representation in [('baseline',baseline_path,'episode'),('selected',a.selected_package/'skill.json','as_saved')]:
            folder=a.output/(entry['name']+'_'+label)
            command=[sys.executable,str(ROOT/'scripts/run_randomized_curriculum.py'),'--mode','curriculum','--split','test','--seed','34100','--count','12','--horizon','1','--seconds',str(deadline),
                     '--representations',representation,'--skill',str(skill),'--scene',entry['scene'],'--placement',*placement,'--output',str(folder)]
            print('SCENE PACKAGE',entry['name'],label,flush=True)
            with (a.output/(entry['name']+'_'+label+'.log')).open('a') as log:process=subprocess.run(command,cwd=ROOT,stdout=log,stderr=log)
            row=dict(scene=entry['name'],skill=label,returncode=process.returncode)
            if (folder/'summary.json').exists():
                summary=json.loads((folder/'summary.json').read_text());row.update(status=summary['status'],groups=summary['groups'])
            results.append(row)
            (a.output/'summary.json').write_text(json.dumps(dict(results=results,deadline_s=deadline,used_for_tuning=False,
                                                               status='completed' if len(results)==6 else 'running'),indent=2)+'\n')
        if scene_fingerprint(entry['scene'])['sha256']!=entry['scene_fingerprint']:raise ValueError('Source scene changed')


if __name__=='__main__':main()
