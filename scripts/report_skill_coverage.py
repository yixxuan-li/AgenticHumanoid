"""Aggregate observed coverage without promoting a skill or inventing success."""
import argparse
import json
from pathlib import Path
import sys
from collections import Counter
import math
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from humanoid_skill_lab.provenance import digest


def classify(row):
    if not row.get("physics_executed"):return row.get("status","not_executed")
    m=row["metrics"]
    if m["success"]:return "success"
    if m["fallen"]:return "fall"
    if m["forbidden_contacts"]:return "forbidden_contact"
    if m.get("distractor_max_displacement_m",0)>.02:return "distractor_disturbance"
    if m["timeout"]:return "timeout"
    if m.get("runtime_reason"):return "runtime: "+m["runtime_reason"]
    if m.get("ordered_goals_completed",0)<m.get("ordered_goals_total",1):return "ordered_goal_not_reached"
    if not m["final_inside"]:return "final_object_outside_region"
    if not m["hand_clear"]:return "hand_not_clear"
    if not m["goal_held"]:return "goal_not_held"
    return "execution_incomplete"


def summarize(rows):
    return dict(cases=len(rows),physics_executed=sum(bool(r.get("physics_executed")) for r in rows),
                successes=sum(bool(r.get("success")) for r in rows),outcomes=dict(Counter(classify(r) for r in rows)))


def coverage(jobs):
    values={k:[] for k in ["robot_offset_x_m","robot_offset_y_m","robot_heading_offset_rad","global_yaw_rad",
                            "object_x_m","object_y_m","goal_delta_x_m","goal_delta_y_m","object_mass_kg","object_friction","distractor_count"]}
    shapes=set();horizons=set()
    for job in jobs:
        case=job["case"];t=case["config"]["task_scene"];horizons.add(case["horizon"])
        yaw=t.get("workcell_yaw",t["yaw"]);origin=t.get("workcell_position",[*t["robot_position"][:2],0.])
        dx=t["robot_position"][0]-origin[0];dy=t["robot_position"][1]-origin[1]
        row=dict(robot_offset_x_m=math.cos(yaw)*dx+math.sin(yaw)*dy,
                 robot_offset_y_m=-math.sin(yaw)*dx+math.cos(yaw)*dy,
                 robot_heading_offset_rad=(t["yaw"]-yaw+math.pi)%(2*math.pi)-math.pi,global_yaw_rad=yaw,
                 object_x_m=t["object_xy"][0],object_y_m=t["object_xy"][1],
                 goal_delta_x_m=t["target_xy"][0]-t["object_xy"][0],goal_delta_y_m=t["target_xy"][1]-t["object_xy"][1],
                 object_mass_kg=t.get("object_mass",.12),object_friction=t.get("object_friction",.4),
                 distractor_count=len(t.get("distractors",[{},{}])))
        shapes.add(t.get("object_geometry",{}).get("shape","box"))
        for k,v in row.items():values[k].append(v)
    return dict(ranges={k:[min(v),max(v)] for k,v in values.items() if v},object_shapes=sorted(shapes),horizons=sorted(horizons),
                meaning="Sampled configurations, including failures and blocked cases; these ranges are not a certified operating envelope")


def test_breakdown(configs, reports):
    if len(configs)!=len(reports):raise ValueError('Test configurations and reports must be paired')
    groups={}
    for cfg,m in zip(configs,reports):
        t=cfg['task_scene'];yaw=t['workcell_yaw']
        dx=t['robot_position'][0]-t['workcell_position'][0]
        dy=t['robot_position'][1]-t['workcell_position'][1]
        heading=abs((t['yaw']-yaw+math.pi)%(2*math.pi)-math.pi)
        offset=math.hypot(dx,dy)
        geometry=t['object_geometry']
        dimensions=' x '.join(f'{2*v:.3f}' for v in geometry['halfsize'])+' m'
        row=dict(physics_executed=m['physics_executed'],success=m['success'],metrics=m)
        for axis,value in [('start_offset','<=4cm' if offset<=.04 else '>4cm'),
                           ('heading_offset','<=0.1rad' if heading<=.1 else '>0.1rad'),
                           ('geometry',geometry['shape']+' '+dimensions),
                           ('distractor_count',str(len(t['distractors'])))]:
            groups.setdefault(axis,{}).setdefault(value,[]).append(row)
    return dict(groups={axis:{v:summarize(rows) for v,rows in values.items()} for axis,values in groups.items()},
                interpretation='Descriptive small-sample slices; overlapping groups, no causal attribution or certified envelope')


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    suites=[]
    for path in sorted(a.root.rglob("suite.json")):
        summary=path.with_name("summary.json")
        if not summary.exists():continue
        suite=json.loads(path.read_text());s=json.loads(summary.read_text())
        if "jobs" not in suite or "results" not in s:continue
        jobs={j["id"]:j for j in suite["jobs"]}
        groups={}
        for row in s["results"]:
            case=jobs[row["id"]]["case"];t=case["config"]["task_scene"]
            for key,value in [("representation",row["representation"]),("horizon",str(row["horizon"])),
                              ("axis",row.get("axis","randomized")),("difficulty",case.get("difficulty","diagnostic")),
                              ("object_shape",t.get("object_geometry",{}).get("shape","box"))]:
                groups.setdefault(key,{}).setdefault(value,[]).append(row)
        suites.append(dict(path=str(path.parent),suite_sha256=digest(path),summary_sha256=digest(summary),status=s["status"],
                           coverage=coverage(suite["jobs"]),
                           totals=summarize(s["results"]),groups={k:{v:summarize(rows) for v,rows in d.items()} for k,d in groups.items()},
                           used_for_tuning=s.get("used_for_tuning"),planned=s["planned"],completed=s["completed"]))
        if a.root/'scene_skill_tests' in path.parents:
            suites[-1].update(raw_status=s['status'],status='superseded_diagnostic',
                note='Stopped 22-second diagnostics; primary paired comparison is scene_skill_tests_protocol at a common 35-second deadline')
    exploration=[]
    for path in sorted((a.root/"agent_exploration").glob("horizon_*/exploration/summary.json")):
        s=json.loads(path.read_text());test=path.parent.parent/"evaluation/summary.json"
        exploration.append(dict(horizon=int(path.parent.parent.name.split("_")[-1]),path=str(path),sha256=digest(path),
                                status=s["status"],api_calls=s["api_calls"],tokens=s["tokens"],episodes=s["episodes"],
                                accepted_skill_version=s["accepted_skill_version"],
                                decisions=[r.get("decision") for r in s["history"]],
                                test=json.loads(test.read_text()) if test.exists() else None))
    controls=None
    control_path=a.root/"control_start_sweep/summary.json"
    if control_path.exists():
        c=json.loads(control_path.read_text())
        controls=dict(status=c["status"],groups=c["groups"],summary_sha256=digest(control_path),
                      manipulation_validated=False,agent_learned=False)
    active={}
    active_path=a.root/"active_perception/exploration/summary.json"
    if active_path.exists():
        s=json.loads(active_path.read_text())
        active={k:s[k] for k in ["status","api_calls","tokens","episodes","accepted_skill_version"]}
        active["decisions"]=[r.get("decision") for r in s["history"]]
    else:
        active["status"]="running" if (a.root/"active_perception").exists() else "not_started"
    active_test=a.root/"active_perception/evaluation/summary.json"
    if active_test.exists():active["evaluation"]=json.loads(active_test.read_text())
    current_stack=a.root/'active_perception/final_stack/summary.json'
    if current_stack.exists():
        current=json.loads(current_stack.read_text())
        active['current_stack_validation']=current['validation']['decision']
        active['current_stack_frozen_evaluation']=current['evaluation']
        cfg=json.loads((current_stack.parent/'experiment.json').read_text())
        active['frozen_test_breakdown']=test_breakdown(cfg['test'],current['evaluation']['reports'])
        active['preferred_evidence']='Fresh-process final_stack validation/evaluation; historical interrupted test is superseded'
    turn=a.root/"turn_probe/metrics.json"
    if turn.exists():active["supporting_turn_probe"]=json.loads(turn.read_text())
    captures=[]
    for folder in sorted(a.root.glob("freiburg*")):
        if not folder.is_dir():continue
        entry=dict(name=folder.name)
        entry['downloads']=[dict(path=str(f),sha256=digest(f),record=json.loads(f.read_text()))
                            for category in ['videos','raw_rgbd']
                            for f in sorted((a.root/category).glob('*'+folder.name+'*.source.json'))]
        for stage in ["pose","splats","mesh"]:
            f=folder/"atlas"/(stage+"_operation.json")
            if f.exists():
                op=json.loads(f.read_text())
                entry[stage]=dict(id=op["id"],done=op["done"],failed=bool(op.get("error")))
        f=folder/"atlas/curation.json"
        if f.exists():
            c=json.loads(f.read_text());entry["curation"]=dict(retained=len(c["retained_real_indices"]),rejected=len(c["rejected_real_indices"]),generated_input_views=len(c["retained_generated"]))
        f=folder/"atlas/calibration.json"
        if f.exists():
            c=json.loads(f.read_text());entry["calibration"]={k:c[k] for k in ["scale","scale_status","floor_rms_native","trajectory_fit"]}
        for name in ["mujoco_validation","isaac_validation","workcell_screen"]:
            f=folder/(name+".json")
            if f.exists():entry[name]=json.loads(f.read_text())
        entry['atlas_splat_viewer']=str(folder/'viewer')
        entry['recommended_physics_scene']=str(folder/'metric_scene')
        entry['splat_to_metric_registration_validated']=False
        metric={}
        for name in ['metric_mujoco_validation','metric_isaac_validation','metric_asset_audit','metric_depth_validation','metric_workcell_screen','control_start_validity']:
            f=folder/(name+'.json')
            if f.exists():metric[name]=json.loads(f.read_text())
        for name in ['metric_controls','screened_metric_controls']:
            f=folder/name/'summary.json'
            if f.exists():
                c=json.loads(f.read_text())
                metric[name]=dict(status=c['status'],physics_episodes=c['physics_episodes'],successes=c['successes'],
                                  groups={task:summarize([r for r in c['results'] if r['task']==task]) for task in ['stand','reach','height']},
                                  manipulation_validated=False,summary_sha256=digest(f))
        f=folder/'metric_rgbd/measured_rgbd_report.json'
        if f.exists():
            c=json.loads(f.read_text());metric['sensor_reference']={k:v for k,v in c.items() if k!='associations'}
            metric['sensor_reference']['max_rgb_depth_timestamp_gap_s']=max(r['time_error_s'] for r in c['associations'])
        entry['metric_sensor_reference']=metric
        captures.append(entry)
    report=dict(protocol="Robot Skill Protocol 1.0 coverage evidence",suites=suites,agent_exploration=exploration,
                control_baselines=controls,active_perception=active,public_captures=captures,
                claims=dict(automatic_verification=False,real_robot_transfer=False,household_long_horizon_validated=False),
                interpretation="Coverage records tested conditions including failures. Whole-workcell transform tests do not establish robustness to independent robot starts. Ordered tabletop pushes are bounded composition tests, not household task generalization.")
    block=a.root/"atlas_mesh_credit_block.json"
    if block.exists():report["atlas_mesh_service_limit"]=json.loads(block.read_text())
    transfer=[]
    transfer_paths=[f for name in ['long_transfer','long_transfer_h3']
                    for f in (a.root/name).glob('horizon_*/exploration/summary.json')]
    for f in sorted(transfer_paths):
        c=json.loads(f.read_text());test=f.parent.parent/'evaluation/summary.json'
        transfer.append(dict(path=str(f),horizon=int(f.parent.parent.name.split('_')[-1]),status=c['status'],episodes=c['episodes'],api_calls=c['api_calls'],
                             tokens=c['tokens'],accepted_skill_version=c['accepted_skill_version'],
                             decisions=[r.get('decision') for r in c['history']],evaluation=json.loads(test.read_text()) if test.exists() else None))
    report['transferred_long_tasks']=transfer
    for study in transfer:
        if study['evaluation']:
            reports=study['evaluation']['reports']
            study['frozen_outcomes']=summarize([dict(physics_executed=m['physics_executed'],success=m['success'],metrics=m) for m in reports])
            study['ordered_progress']=dict(Counter(f"{m['ordered_goals_completed']}/{m['ordered_goals_total']}" for m in reports))
    model_studies=[dict(path=e['path'],api_calls=e['api_calls'],tokens=e['tokens']) for e in exploration]
    if 'api_calls' in active:model_studies.append(dict(path=str(active_path),api_calls=active['api_calls'],tokens=active['tokens']))
    model_studies.extend(dict(path=e['path'],api_calls=e['api_calls'],tokens=e['tokens']) for e in transfer)
    report['model_usage']=dict(completed_study_summaries=model_studies,
        api_calls=sum(e['api_calls'] for e in model_studies),tokens=sum(e['tokens'] for e in model_studies),
        note='Recorded usage from available study summaries; source reconstruction calls and unfinished studies are separate')
    primary=a.root/'scene_skill_tests_protocol/summary.json'
    if primary.exists():report['primary_scene_skill_comparison']=json.loads(primary.read_text())
    independent=a.root/'independent_factors_frozen'
    if (independent/'summary.json').exists():
        s=json.loads((independent/'summary.json').read_text());suite=json.loads((independent/'suite.json').read_text())
        jobs={j['id']:j for j in suite['jobs']};executed=[r for r in s['results'] if r['physics_executed']]
        report['postselection_independent_factors']=dict(status=s['status'],planned=s['planned'],completed=s['completed'],
            totals=summarize(s['results']),used_for_tuning=False,api_calls=0,source_skill_sha256=suite['source_skill_sha256'],
            condition_breakdown=test_breakdown([jobs[r['id']]['case']['config'] for r in executed],
                                              [r['metrics'] for r in executed]))
    report['long_task_comparison_note']='Transfer studies change seeds, contact initializer, authored root advances and independent shape schedule; not a matched ablation against the initial exploration.'
    report['provenance_notes']=dict(historical_cached_processes='See loaded_source_provenance.json in historical study folders',
                                   final_stack='Fresh process; source hashes frozen at first manifest; explicit source snapshots retained locally',
                                   repeated_audit='representation_audit_frozen repeats the same 48 configurations; do not count it as 48 new independent layouts')
    report['source_snapshots']=[]
    for folder in sorted(a.root.glob('source_snapshot*')):
        for name in ['index.json','snapshot.json']:
            f=folder/name
            if not f.exists():continue
            c=json.loads(f.read_text())
            report['source_snapshots'].append(dict(path=str(folder),index_sha256=digest(f),
                file_count=len(c.get('files',{})),
                metadata={k:v for k,v in c.items() if k not in ['files','source_hashes','physics_source_hashes']}))
    metrics=list(a.root.rglob("metrics.json"))
    report["total_recorded_physics_episodes"]=sum(json.loads(f.read_text()).get("physics_executed",False) for f in metrics)
    checks=dict(initial_exploration=len(exploration)==3 and all(e['test'] and e['test']['episodes']==6 for e in exploration),
        active_frozen=active.get('current_stack_frozen_evaluation',{}).get('episodes')==12,
        transferred_frozen=len(transfer)==2 and all(e['evaluation'] and e['evaluation']['episodes']==6 for e in transfer),
        paired_scenes=report.get('primary_scene_skill_comparison',{}).get('status')=='completed',
        independent_factors=report.get('postselection_independent_factors',{}).get('status')=='completed',
        control_baselines=bool(controls and controls['status']=='completed'),
        frozen_audit=any(s['path']==str(a.root/'representation_audit_frozen') and s['status']=='completed' for s in suites))
    report['completion']=dict(status='completed' if all(checks.values()) else 'running',checks=checks,
        note='Preserved superseded partial diagnostics are not pending work')
    report['generated_at_utc']=datetime.now(timezone.utc).isoformat()
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"suites":len(suites),"completed_cases":sum(s["completed"] for s in suites),"exploration_horizons":len(exploration)}))


if __name__=="__main__":main()
