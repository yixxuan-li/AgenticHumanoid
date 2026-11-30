"""Package measured control baselines with protocol contracts and run hashes."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from humanoid_skill_lab.provenance import canonical_hash,digest
from humanoid_skill_lab.skills.protocol import load_package
from humanoid_skill_lab.skills.schema import load


def save(path,value):path.write_text(json.dumps(value,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser();p.add_argument("--runs",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    summary=json.loads((a.runs/"summary.json").read_text())
    if summary["status"]!="completed":raise ValueError("Complete the sweep before packaging")
    a.output.mkdir(parents=True,exist_ok=False)
    for task,filename in [("stand","stand"),("reach","reach"),("height","body_height")]:
        out=a.output/task;out.mkdir()
        program=load(ROOT/f"humanoid_skill_lab/configs/{filename}.json");program["frame"]="episode"
        rows=[r for r in summary["results"] if r["task"]==task]
        evidence=[]
        for row in rows:
            r=dict(id=row["id"],configuration=row["config"],status=row["status"],physics_executed=row["physics_executed"],success=row["success"])
            if row["physics_executed"]:
                folder=a.runs/row["id"]
                r.update(metrics_sha256=digest(folder/"metrics.json"),manifest_sha256=digest(folder/"manifest.json"),metrics=row["metrics"])
            evidence.append(r)
        validation=dict(status="evaluated",scope="Independent-start authored tabletop control sweep; controller probes only",
                        acquisition_type="authored_control_baseline",cases=len(rows),
                        physics_episodes=sum(r["physics_executed"] for r in rows),successes=sum(r["success"] for r in rows),
                        manipulation_validated=False,agent_learned=False,evidence=["evidence.json"])
        contract=dict(protocol_version="1.0",name=program["name"],skill_version=program["version"],
                      description={"stand":"Maintain stable standing","reach":"Reach a robot-start-frame wrist target","height":"Lower and restore pelvis height"}[task],
                      implementation=dict(kind="stage_program",path="skill.json",sha256=canonical_hash(program)),inputs={},
                      coordinates=dict(pose_frame="world",offset_frame="episode",length="m",time="s",quaternion="wxyz"),
                      requirements=["Unitree G1 rubber hands","MuJoCo / ScaleBridge / frozen ScaleBFM","50Hz policy / 200Hz physics","calibrated initial standing pose"],
                      preconditions=["robot_ready","collision_free_start"],execution=dict(entrypoint="humanoid_skill_lab.skills.protocol:run",timeout_s={"stand":8,"reach":10,"height":14}[task]),
                      success_criterion=task+"_probe_v1",declared_effects=[],validation=validation)
        save(out/"skill.json",program);save(out/"skill.contract.json",contract);save(out/"evidence.json",evidence)
        (out/"README.md").write_text(f"# {contract['description']}\n\nEvaluated control baseline: {validation['successes']}/{validation['cases']} sweep cases succeeded. This is not an agent-learned manipulation skill. See `skill.contract.json` and `evidence.json`. The package adapter requires a host implementing `{task}_probe_v1`; the measurements use the existing runner's probe criteria.\n")
        load_package(out)
    print("Saved three evaluated protocol packages:",a.output)


if __name__=="__main__":main()
