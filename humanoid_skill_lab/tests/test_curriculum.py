"""Check that randomized tasks test independent starts and measured goal order."""
from copy import deepcopy
from dataclasses import replace
import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from humanoid_skill_lab.exploration.curriculum import active_perception_program, adapt_program, generate_cases, representation_cases
from humanoid_skill_lab.integrations.task_scene import validate_task
from humanoid_skill_lab.integrations.screened_workcell import place_task
from humanoid_skill_lab.integrations.scalebridge.reference_provider import ReferenceProvider
from humanoid_skill_lab.skills.primitives import start
from humanoid_skill_lab.skills.runtime import SkillRuntime
from humanoid_skill_lab.skills.schema import check, ValidationError
from humanoid_skill_lab.types import BeliefState, Pose
from humanoid_skill_lab.perception.state_estimator import observed_region_membership
from humanoid_skill_lab.provenance import ROOT, canonical_hash


def provider():
    p=ReferenceProvider({"selected_body_names":["pelvis","right_wrist_yaw_link"]})
    p.reset(np.array([[0.,0.,.76],[.1,-.2,.8]]),np.tile([1.,0,0,0],(2,1)))
    return p


def test_distractor_sampling_can_vary_within_every_horizon():
    cases=generate_cases(38100,80,'test',independent_shapes=True,independent_distractors=True)
    assert cases==generate_cases(38100,80,'test',independent_shapes=True,independent_distractors=True)
    for horizon in [1,2,3]:
        assert {len(c['config']['task_scene']['distractors']) for c in cases if c['horizon']==horizon}=={0,1,2,3}
    for case in cases:validate_task(case['config']['task_scene'])


def belief(now=0., yaw=0., origin=None):
    r=Rotation.from_euler("z",yaw)
    origin=np.zeros(3) if origin is None else origin
    return BeliefState(now,{name:Pose(tuple(origin+r.apply(pos)),(1.,0,0,0),"world",now,"camera")
                           for name,pos in [("object",[.45,-.18,.615]),("target",[.585,-.18,.578])]}, {})


def test_seeded_splits_are_reproducible_and_physically_distinct():
    seen=set()
    for seed,split in [(5100,"development"),(6100,"validation"),(7100,"test")]:
        cases=generate_cases(seed,24,split)
        assert cases==generate_cases(seed,24,split)
        assert {c["horizon"] for c in cases}=={1,2,3}
        assert {c["config"]["task_scene"]["object_geometry"]["shape"] for c in cases}=={"box","cylinder"}
        for case in cases:
            task=validate_task(case["config"]["task_scene"])
            identity=canonical_hash(task)
            assert identity not in seen
            seen.add(identity)
            assert not np.allclose(task["robot_position"][:2],task["workcell_position"][:2])


def test_reconstructed_placement_preserves_relative_layout(tmp_path):
    config = generate_cases(43200, 1, "test")[0]["config"]
    source = config["task_scene"]
    placed = place_task(config, tmp_path, (2., 3., .7))
    target = placed["task_scene"]
    for key in ("object_xy", "target_xy", "distractors"):
        assert target[key] == source[key]
    for task in (source, target):
        assert task["robot_position"][2] == .76
    expected_offset = Rotation.from_euler("z", .7 - source["workcell_yaw"]).apply(
        np.subtract(source["robot_position"], source["workcell_position"]))[:2]
    np.testing.assert_allclose(np.subtract(target["robot_position"][:2], [2., 3.]), expected_offset)
    assert target["yaw"] - target["workcell_yaw"] == pytest.approx(source["yaw"] - source["workcell_yaw"])
    assert "scene_directory" not in config


def test_shape_schedule_is_not_confounded_with_task_horizon():
    cases=generate_cases(25100,24,'development',independent_shapes=True)
    for horizon in [1,2,3]:
        geometries=[c['config']['task_scene']['object_geometry'] for c in cases if c['horizon']==horizon]
        assert {g['shape'] for g in geometries}=={'box','cylinder'}
        assert len({canonical_hash(g) for g in geometries})==6


def test_goal_frame_rotates_with_observations_not_robot_start():
    stage={"primitive":"move_hand_relative","parameters":{
        "reference":"object","offset":[-.20,0,.10],"duration":3.,"offset_frame":"goal",
        "direction_references":["object","target"],"quaternion_wxyz":[1.,0,0,0]}}
    p=provider();start(stage,belief(),p,0)
    expected=p.goal[1].copy()
    yaw=.8;origin=np.array([1.,-1.,0.]);r=Rotation.from_euler("z",yaw)
    p=provider();p.reset(r.apply(p.positions)+origin,(r*Rotation.from_quat(p.rotations,scalar_first=True)).as_quat(scalar_first=True))
    start(stage,belief(yaw=yaw,origin=origin),p,0)
    np.testing.assert_allclose(p.goal[1],r.apply(expected)+origin)


def test_snapshot_stages_and_references_cannot_execute():
    p = provider()
    snapshot = {"id": "capture", "primitive": "snapshot",
                "parameters": {"references": ["object", "target"], "duration": .1}}
    runtime = SkillRuntime({"name": "archived", "version": 1, "max_transitions": 1,
                            "stages": [snapshot]}, p)
    runtime.update(0., belief())
    assert runtime.outcome == "failure"
    assert runtime.reason == "spatial_memory_unavailable"
    stage = {"primitive": "move_hand_relative",
             "parameters": {"reference": "snapshot_object", "offset": [-.2, 0, .1], "duration": 3.}}
    with pytest.raises(ValueError, match="spatial_memory_unavailable"):
        start(stage, BeliefState(0., {}, {}), p, 0.)


def test_rax_style_requires_new_measurements_before_contact_and_push():
    original = json.loads((ROOT / "skill_library/push_active_perception_20261126/skill.json").read_text())
    program = adapt_program(original, "rax_style_reobserve")
    stages = {stage["id"]: stage for stage in program["stages"]}
    for previous, motion in [("g0_above", "g0_contact"), ("g0_contact", "g0_push")]:
        sense = stages[stages[previous]["next"]]
        assert sense["success_when"] == "poses_available(object,target)"
        assert sense["on_timeout"] == "abort"
        capture = stages[sense["next"]]
        assert capture["primitive"] == "snapshot"
        assert capture["parameters"]["references"] == ["object", "target"]
        assert capture["next"] == motion
        assert stages[motion]["parameters"]["offset_frame"] == "goal"


def test_adaptive_stance_uses_measured_root_and_clamps_episode_target():
    original = json.loads((ROOT / "skill_library/push_active_perception_20261126/skill.json").read_text())
    program = adapt_program(original, "hybrid_approach")
    stance = next(stage for stage in program["stages"] if stage["id"] == "adapt_stance")
    p = provider()
    nominal = replace(belief(), root_position=(0., 0., .76))
    assert not start(stance, nominal, p, 0., "episode")["commanded"]
    shifted = replace(nominal, root_position=(-.15, .16, .76))
    decision = start(stance, shifted, p, 0., "episode")
    assert decision["commanded"]
    np.testing.assert_allclose(decision["target_world_m"], [-.06, .055, .76])
    assert stance["next"] == "sense_after_stance"
    with pytest.raises(ValueError, match="fresh measured root"):
        start(stance, belief(), p, 0., "episode")


def test_ordered_adaptive_stance_binds_each_marker():
    source = ROOT / "skill_library/push_active_perception_20261126/skill.json"
    program = adapt_program(json.loads(source.read_text()), "ordered_adaptive", 3)
    stages = {stage["id"]: stage for stage in program["stages"]}
    for phase, goal in enumerate(("waypoint_1", "waypoint_2", "target")):
        stance = stages[f"p{phase}_adapt"]
        assert stance["parameters"]["goal"] == goal
        assert stance["parameters"]["nominal_forward"] == .1 * phase
        sense = stages[stance["next"]]
        assert sense["success_when"] == f"poses_available(object,{goal})"


def test_landmark_orientation_uses_bearing_and_clamps_yaw():
    stage = {"primitive": "orient_to_pose", "parameters": {"reference": "target", "duration": 3., "max_yaw": .3}}
    observed = replace(belief(), root_position=(0., -.5, .76))
    p = provider()
    decision = start(stage, observed, p, 0., "episode")
    assert decision["target_episode_yaw_rad"] == pytest.approx(.3)
    np.testing.assert_allclose(p.goal[0], p.positions[0])
    np.testing.assert_allclose(p.rotation_goal[0], Rotation.from_euler("z", .3).as_quat(scalar_first=True))


def test_live_pose_age_cannot_be_relaxed():
    program=json.loads((ROOT/"humanoid_skill_lab/configs/push.json").read_text())
    program["stages"][1]["parameters"]["max_pose_age"]=10.
    with pytest.raises(ValidationError,match="freshness"):
        check(program)


def test_navigation_waypoint_rotates_with_start_and_bounds_speed():
    stage = {"id": "walk", "primitive": "navigate_waypoint",
             "parameters": {"position": [.45, 0.], "duration": 5.}}
    program = {"name": "walk", "version": 1, "frame": "episode",
               "max_transitions": 1, "stages": [stage]}
    check(program)
    p = provider()
    p.frame_rotation = Rotation.from_euler("z", np.pi / 2).as_matrix()
    start(stage, belief(), p, 0., "episode")
    np.testing.assert_allclose(p.goal[0], [0., .45, .76], atol=1e-8)
    fast = deepcopy(stage)
    fast["parameters"]["duration"] = 2.
    with pytest.raises(ValueError, match="Navigation reference speed"):
        start(fast, belief(), provider(), 0., "episode")


def test_ordered_program_reobserves_each_subgoal():
    original=json.loads((ROOT/"skill_library/push_camera_20261124/skill.json").read_text())
    p=adapt_program(original,"goal_snapshot",3)
    captures=[s for s in p["stages"] if s["primitive"]=="snapshot"]
    assert [s["parameters"]["references"] for s in captures]==[
        ["object","waypoint_1"],["object","waypoint_2"],["object","target"]]
    assert p["max_transitions"]==len(p["stages"])


def test_direct_runtime_rejects_archived_snapshot_scan_without_motion():
    original=json.loads((ROOT/"skill_library/push_camera_20261124/skill.json").read_text())
    p=provider();commands=[];command=p.command
    def record(now,body,position,duration,quaternion=None):
        commands.append(body);command(now,body,position,duration,quaternion)
    p.command=record
    runtime=SkillRuntime(active_perception_program(original),p)
    for now in np.arange(0,15,.02):runtime.update(float(now),BeliefState(float(now),{},{}))
    assert runtime.outcome == "failure"
    assert runtime.reason == "spatial_memory_unavailable"
    assert not commands
    assert runtime.visits == 0


def test_root_orientation_commands_cannot_request_roll_or_pitch():
    program=json.loads((ROOT/"humanoid_skill_lab/configs/turn.json").read_text())
    program["stages"][1]["parameters"]["quaternion_wxyz"]=[float(np.cos(.1)),float(np.sin(.1)),0,0]
    with pytest.raises(ValidationError,match="upright"):
        check(program)


@pytest.mark.parametrize('yaw',[0.,np.pi/4,np.pi/2])
def test_region_predicate_uses_rotated_full_footprint(yaw):
    rotation=Rotation.from_euler('z',yaw)
    q=tuple(rotation.as_quat(scalar_first=True))
    target=Pose((1.,2.,.578),q,'world',0.,'camera')
    geometry={'shape':'box','halfsize':[.04]*3}
    def obj(offset):
        return Pose(tuple(np.asarray(target.position)+rotation.apply([offset,0,.037])),q,'world',0.,'camera')
    assert observed_region_membership(obj(.02),target,geometry)
    assert not observed_region_membership(obj(.03),target,geometry)


@pytest.mark.integration
def test_final_goal_alone_cannot_complete_ordered_task(tmp_path):
    import mujoco
    from humanoid_skill_lab.runner import make_scene
    from humanoid_skill_lab.evaluation.oracle import Evaluator
    task=deepcopy(representation_cases()[0]["config"]["task_scene"])
    task["waypoints"]=[[.55,-.185]];task["target_xy"]=[.70,-.185]
    model=mujoco.MjModel.from_xml_path(str(make_scene(tmp_path,{"task_scene":task})))
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    evaluator=Evaluator(model,data,waypoints=["env_waypoint_1"])
    q=model.jnt_qposadr[model.joint("env_cube_free").id]
    data.qpos[q:q+3]=[.70,-.185,.615]
    for i in range(100):
        data.time=i*.02;mujoco.mj_forward(model,data);evaluator.update(data,[])
    assert evaluator.goal_index==0
    data.qpos[q:q+3]=[.55,-.185,.615]
    for i in range(20):
        data.time=2.+i*.02;mujoco.mj_forward(model,data);evaluator.update(data,[])
    assert evaluator.goal_index==1
