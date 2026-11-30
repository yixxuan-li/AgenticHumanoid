"""Seeded independent starts, authored props, and ordered continuous-state tasks."""
from copy import deepcopy
import numpy as np
from humanoid_skill_lab.skills.schema import check


GEOMETRIES = [
    {"shape":"box","halfsize":[.04,.04,.04]},
    {"shape":"box","halfsize":[.03,.04,.03]},
    {"shape":"box","halfsize":[.05,.03,.04]},
    {"shape":"cylinder","halfsize":[.035,.035,.04]},
    {"shape":"box","halfsize":[.035,.035,.05]},
    {"shape":"cylinder","halfsize":[.045,.045,.03]},
]


def generate_cases(seed, count, split, independent_shapes=False, independent_distractors=False):
    rng = np.random.default_rng(seed)
    cases = []
    shape_counts={1:0,2:0,3:0}
    for index in range(count):
        # Change physical robot start independently of the support and props.
        yaw = float(rng.uniform(-np.pi,np.pi))
        origin = [float(rng.uniform(-2,2)),float(rng.uniform(-2,2)),0.]
        rotation = np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        difficulty=index%3
        dx,dy,heading=[(.025,.02,.08),(.06,.04,.25),(.12,.08,.5)][difficulty]
        offset = rng.uniform([-dx,-dy],[dx,dy])
        robot_xy = np.asarray(origin[:2])+rotation@offset
        horizon = [1,1,2,3][index%4]
        start = rng.uniform([.425,-.205],[.465,-.155]) if difficulty==0 else rng.uniform([.405,-.28],[.45 if horizon==3 else .50,-.10])
        # Distinct 13cm-wide markers; the full prop must occupy
        # each in order. Success cannot be inferred from final location alone.
        delta = rng.uniform([.115,-.018],[.125,.018]) if horizon == 3 else rng.uniform([.12,-.022],[.14,.022])
        goals = [start+delta*(i+1) for i in range(horizon)]
        geometry_index=[0,3,1,5,2,4][shape_counts[horizon]%6] if independent_shapes else index%len(GEOMETRIES)
        shape_counts[horizon]+=1
        geometry = deepcopy(GEOMETRIES[geometry_index])
        distractors = []
        distractor_count=int(rng.integers(0,4)) if independent_distractors else index%4
        for _ in range(distractor_count):
            for attempt in range(100):
                xy=rng.uniform([.42,.17],[.84,.31])
                if all(np.linalg.norm(xy-np.asarray(item["xy"]))>=.085 for item in distractors):
                    distractors.append({"xy":xy.tolist()});break
        task = dict(robot_position=[*robot_xy.tolist(),.76],yaw=yaw+float(rng.uniform(-heading,heading)),
                    workcell_position=origin,workcell_yaw=yaw,support="added_table",support_height=.575,
                    object_xy=start.tolist(),target_xy=goals[-1].tolist(),waypoints=[g.tolist() for g in goals[:-1]],
                    object_geometry=geometry,object_yaw=float(rng.uniform(-.25,.25)),
                    object_mass=float(rng.uniform(.08,.24)),object_friction=float(rng.uniform(.25,.65)),
                    distractors=distractors)
        cases.append(dict(id=f"{split}_{index:03d}",horizon=horizon,difficulty=["near","moderate","wide"][difficulty],task_type="ordered_push" if horizon>1 else "push",
                          config=dict(seed=seed+index,split=split,observation_mode="onboard_vision",seconds=22.*horizon,mode=2,task_scene=task)))
    return cases


def representation_cases():
    """Paired diagnostic controls; kept separate from exploration/test splits."""
    cases = []
    for i,(yaw,xy) in enumerate([(0.,[0.,0.]),(np.pi/2,[0.,0.]),(-np.pi/2,[1.,-1.]),(.7,[-1.,1.])]):
        task = dict(robot_position=[*xy,.76],yaw=yaw,workcell_position=[*xy,0.],workcell_yaw=yaw,
                    support="added_table",support_height=.575,object_xy=[.455,-.185],target_xy=[.585,-.185],distractors=[])
        cases.append(dict(id=f"transform_{i}",horizon=1,task_type="push",axis="global_transform",
                          config=dict(seed=4100+i,split="diagnostic",seconds=22.,mode=2,observation_mode="onboard_vision",task_scene=task)))
    base=deepcopy(cases[0])
    changes=[("robot_near",{"robot_position":[.03,0.,.76]}),
             ("robot_far",{"robot_position":[-.03,0.,.76]}),
             ("robot_left",{"robot_position":[0.,.035,.76]}),
             ("robot_heading",{"yaw":.18}),
             ("object_near",{"object_xy":[.43,-.185],"target_xy":[.56,-.185]}),
             ("object_far",{"object_xy":[.48,-.185],"target_xy":[.61,-.185]}),
             ("goal_diagonal",{"target_xy":[.575,-.125]}),
             ("goal_longer",{"target_xy":[.635,-.185]})]
    for i,(name,change) in enumerate(changes):
        case=deepcopy(base);case.update(id=name,axis="independent_start_or_goal")
        case["config"]["seed"]=4200+i;case["config"]["task_scene"].update(change);cases.append(case)
    return cases


def adapt_program(original, representation, horizon=1):
    """Explicit authored representation candidates, not a learned skill claim."""
    program = deepcopy(original)
    if representation == "as_saved":
        return check(program)
    if representation in {"ordered_fixed", "ordered_adaptive"}:
        return transferred_ordered_program(program, horizon, adaptive=representation == "ordered_adaptive")
    if representation in {"hybrid_approach", "hybrid_approach_tuned"}:
        if horizon != 1 or not {"g0_capture", "g0_contact", "g0_push", "abort"} <= {
            stage["id"] for stage in program["stages"]
        }:
            raise ValueError("Hybrid approach requires the selected single-goal push")
        stages = program["stages"]
        capture = next(i for i, stage in enumerate(stages) if stage["id"] == "g0_capture")
        tuned = representation == "hybrid_approach_tuned"
        for stage in stages[:capture]:
            if stage.get("next") == "g0_capture":
                stage["next"] = "adapt_stance"
        push = next(stage for stage in stages if stage["id"] == "g0_push")
        contact = next(stage for stage in stages if stage["id"] == "g0_contact")
        if tuned:
            contact["parameters"]["offset"][0] = -.15
            push["parameters"]["offset"][0] = -.07
        stages[capture:capture] = [
            {"id": "adapt_stance", "primitive": "adapt_push_stance",
             "parameters": {"duration": 2., "gain": .8 if tuned else .55,
                            "deadband": .025, "reach_x": .49 if tuned else .50,
                            "push_offset": push["parameters"]["offset"][0]},
             "next": "sense_after_stance"},
            {"id": "sense_after_stance", "primitive": "observe",
             "parameters": {"duration": .1}, "success_when": "poses_available(object,target)",
             "timeout": .8, "next": "g0_capture", "on_timeout": "abort"},
        ]
        program.update(name=representation, version=program["version"] + 1,
                       max_transitions=program["max_transitions"] + 2)
        return check(program)
    if representation == "rax_style_reobserve":
        if horizon != 1 or not {"g0_capture", "g0_contact", "g0_push", "abort"} <= {
            stage["id"] for stage in program["stages"]
        }:
            raise ValueError("RAX-style comparison requires the selected single-goal push")
        stages = []
        for stage in program["stages"]:
            destination = stage.get("next")
            if destination in {"g0_contact", "g0_push"}:
                sense = destination + "_sense"
                capture = destination + "_capture"
                stage["next"] = sense
                stages.extend([
                    stage,
                    {"id": sense, "primitive": "observe", "parameters": {"duration": .1},
                     "success_when": "poses_available(object,target)", "timeout": .8,
                     "next": capture, "on_timeout": "abort"},
                    {"id": capture, "primitive": "snapshot",
                     "parameters": {"references": ["object", "target"], "duration": .1},
                     "next": destination},
                ])
            else:
                stages.append(stage)
        program.update(name=program["name"] + "_rax_style_reobserve",
                       stages=stages, max_transitions=program["max_transitions"] + 4)
        return check(program)
    if representation == "world":
        return check(program)
    program["frame"] = "episode"
    if representation == "episode":
        return check(program)
    if representation not in {"goal_live", "goal_snapshot"}:
        raise ValueError("Unknown representation")
    stages = []
    for goal_index in range(horizon):
        goal = f"waypoint_{goal_index+1}" if goal_index < horizon-1 else "target"
        prefix=f"g{goal_index}_"
        stages.append({"id":prefix+"settle","primitive":"wait","parameters":{"duration":2. if goal_index==0 else 1.}})
        refs=["object",goal]
        if representation == "goal_snapshot":
            stages.append({"id":prefix+"capture","primitive":"snapshot","parameters":{"references":refs,"duration":.1}})
            refs=["snapshot_"+name for name in refs]
        for stage in original["stages"][1:]:
            stage=deepcopy(stage);stage["id"]=prefix+stage["id"];stage.pop("next",None)
            if stage["primitive"] == "move_hand_relative":
                p=stage["parameters"]
                p["reference"] = refs[0] if p["reference"]=="object" else refs[1]
                p.update(offset_frame="goal",direction_references=refs)
                if representation == "goal_snapshot":p["max_pose_age"]=20.
            stages.append(stage)
    for stage,next_stage in zip(stages,stages[1:]):stage["next"]=next_stage["id"]
    program.update(stages=stages,max_transitions=len(stages),version=original["version"]+1)
    return check(program)


def transferred_ordered_program(component, horizon, *, adaptive=False):
    """Reuse a selected contact sequence with fresh sensing and small advances.

    This is an authored transfer initializer, not evidence of composition success.
    Recovery scanning can be added by the exploring agent under the same budget.
    """
    if horizon not in {2,3}:raise ValueError('Expected a two- or three-goal task')
    lookup={s['id']:s for s in component['stages']}
    stage=component['stages'][0];visited=set()
    while stage['primitive']!='snapshot':
        if stage['id'] in visited or stage.get('next') is None:raise ValueError('No default-path capture')
        visited.add(stage['id']);stage=lookup[stage['next']]
    core=[];visited=set()
    while True:
        if stage['id'] in visited:raise ValueError('Contact component must have an acyclic default path')
        visited.add(stage['id']);core.append(stage)
        if stage.get('next') is None:break
        stage=lookup[stage['next']]
    stages=[]
    for i in range(horizon):
        goal=f'waypoint_{i+1}' if i<horizon-1 else 'target';prefix=f'p{i}_'
        next_phase=f'p{i+1}_advance' if i<horizon-1 else None
        if i:
            stages.append(dict(id=prefix+'advance',primitive='move_root_world',
                               parameters=dict(position=[.10*i,0.,.76],duration=3.5),next=prefix+'settle'))
        stages.append(dict(id=prefix+'settle',primitive='wait',parameters=dict(duration=2. if i==0 else .8),next=prefix+'observe'))
        capture = prefix + core[0]['id']
        condition = f'poses_available(object,{goal})'
        stages.append(dict(id=prefix+'observe',primitive='observe',parameters=dict(duration=.1),
                           success_when=condition,timeout=1.,on_timeout='abort',
                           next=prefix+'adapt' if adaptive else capture))
        if adaptive:
            push = next(stage for stage in core if stage["id"] == "g0_push")
            stages.extend([
                dict(id=prefix+'adapt', primitive='adapt_push_stance',
                     parameters=dict(duration=2., gain=.55, deadband=.025, reach_x=.50,
                                     push_offset=push["parameters"]["offset"][0], goal=goal, nominal_forward=.1*i),
                     next=prefix+'resense'),
                dict(id=prefix+'resense', primitive='observe', parameters=dict(duration=.1),
                     success_when=condition, timeout=.8, on_timeout='abort', next=capture),
            ])
        def bind(name):return name.replace('target',goal) if name in {'target','snapshot_target'} else name
        for original in core:
            stage=deepcopy(original);stage['id']=prefix+stage['id']
            stage['next']=prefix+stage['next'] if stage.get('next') else next_phase
            if stage.get('on_timeout'):
                stage['on_timeout']=prefix+stage['on_timeout'] if stage['on_timeout'] in {s['id'] for s in core} else 'abort'
            if stage.get('success_when') in {'object_in_region(object,target)','poses_available(object,target)'}:
                stage['success_when']=stage['success_when'].replace(',target)',f',{goal})')
            params=stage['parameters']
            if 'reference' in params:params['reference']=bind(params['reference'])
            for key in ['references','direction_references']:
                if key in params:params[key]=[bind(name) for name in params[key]]
            stages.append(stage)
    stages.append(dict(id='abort',primitive='wait',parameters=dict(duration=.1)))
    program=deepcopy(component);program.update(name=f'push_ordered_adaptive_{horizon}' if adaptive else f'push_ordered_active_{horizon}',
                                               version=1,stages=stages,max_transitions=len(stages))
    return check(program)


def compose_subtasks(single, horizon):
    """Repeat a frozen single-goal controller with fresh observations per goal.

    This changes bindings and stage IDs only; it does not reset physics or
    fabricate a successful intermediate effect.
    """
    if horizon not in {1,2,3}:
        raise ValueError("Unsupported bounded task horizon")
    if horizon==1:return deepcopy(single)
    program=deepcopy(single)
    stages=[]
    for i in range(horizon):
        goal=f"waypoint_{i+1}" if i<horizon-1 else "target"
        def binding(name):
            return name.replace("target",goal) if name in {"target","snapshot_target"} else name
        for original in single["stages"]:
            stage=deepcopy(original);stage["id"]=f"g{i}_"+stage["id"]
            for key in ["next","on_timeout"]:
                if stage.get(key) is not None:stage[key]=f"g{i}_"+stage[key]
            if stage.get("success_when") in {"object_in_region(object,target)","poses_available(object,target)"}:
                stage["success_when"]=stage["success_when"].replace(",target)",f",{goal})")
            if stage.get("success_when")=="visible(target)":stage["success_when"]=f"visible({goal})"
            p=stage["parameters"]
            if "reference" in p:p["reference"]=binding(p["reference"])
            for key in ["references","direction_references"]:
                if key in p:p[key]=[binding(name) for name in p[key]]
            stages.append(stage)
        # The supported component must have one ordinary exit; retries remain
        # bounded within each copy. Reject alternate successful exits rather
        # than silently producing a different controller.
        exits=[s for s in stages if s["id"].startswith(f"g{i}_") and s.get("next") is None]
        if len(exits)!=1:raise ValueError("Composition requires a component with one exit")
        if i<horizon-1:exits[0]["next"]=f"g{i+1}_"+single["stages"][0]["id"]
    program.update(stages=stages,max_transitions=single["max_transitions"]*horizon)
    return check(program)


def active_perception_program(original):
    """Bounded camera reorientation using only whole-body references and RGB-D.

    Authored experimental initializer; capability still requires physical tests.
    Unavailable poses exit without a blind hand motion.
    """
    program=adapt_program(original,"goal_snapshot",1)
    capture=program["stages"][1]["id"]
    stages=[{"id":"settle","primitive":"wait","parameters":{"duration":2.},"next":"sense_center"}]
    for label,yaw,on_timeout in [("center",None,"turn_right"),("right",-.30,"turn_left"),("left",.30,"abort")]:
        if yaw is not None:
            stages.append({"id":"turn_"+label,"primitive":"move_root_world",
                           "parameters":{"position":[0.,0.,.76],"duration":3.,"quaternion_wxyz":[float(np.cos(yaw/2)),0.,0.,float(np.sin(yaw/2))]},
                           "next":"sense_"+label})
        stages.append({"id":"sense_"+label,"primitive":"observe","parameters":{"duration":.1},
                       "success_when":"poses_available(object,target)","timeout":.8,"next":capture,"on_timeout":on_timeout})
    stages.extend(program["stages"][1:])
    stages.append({"id":"abort","primitive":"wait","parameters":{"duration":.1}})
    program.update(name="push_active_perception",version=1,stages=stages,max_transitions=len(stages))
    return check(program)
