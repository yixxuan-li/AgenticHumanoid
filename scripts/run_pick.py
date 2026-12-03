"""Exploratory Dex3 contact-grasp benchmark driven by the released BFM.

The added red benchmark block is reset near an accessible table edge. The video-
observed prop is not moved. No weld, object force, or kinematic root motion is used.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('EGL_PLATFORM','surfaceless')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation,Slerp
from scene_reconstruction.scalebfm import ScaleBFM,RobotState,build_robot_scene
from scene_reconstruction.provenance import scene_fingerprint


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--video',action='store_true');p.add_argument('--seconds',type=float,default=15.)
    p.add_argument('--root-y',type=float,default=1.58);p.add_argument('--wrist-forward-offset',type=float);p.add_argument('--wrist-height-offset',type=float)
    p.add_argument('--wrist-lateral-offset',type=float,default=0.)
    p.add_argument('--root-x',type=float,default=3.95);p.add_argument('--root-height',type=float,default=.76)
    p.add_argument('--block-x',type=float,default=3.95);p.add_argument('--block-y',type=float,default=2.03);p.add_argument('--run-name',default='trial')
    p.add_argument('--scene',type=Path,default=Path('outputs/worldlabs_scene/scene.xml'))
    p.add_argument('--navigate-first',action='store_true');p.add_argument('--navigation-speed',type=float,default=.12)
    p.add_argument('--slow-grasp',action='store_true')
    p.add_argument('--pose-servo',action='store_true',help='Integral task-space correction through BFM references, using simulator body state')
    p.add_argument('--settled-root-height',type=float,default=.78)
    p.add_argument('--transfer',action='store_true',help='Use the screened Japanese modern transfer workcell')
    p.add_argument('--splats',type=Path,help='Use head-mounted Warp RGB-D to localize both transfer markers')
    p.add_argument('--warp-physics',action='store_true',help='Step the same Warp world used by the head camera')
    p.add_argument('--transfer-program',type=Path,help='JSON program containing bounded pick and place actions')
    p.add_argument('--source-offset',type=float,nargs=2,default=(0.,0.),metavar=('X','Y'))
    p.add_argument('--destination-offset',type=float,nargs=2,default=(0.,0.),metavar=('X','Y'))
    p.add_argument('--hide-marker',choices=('block','destination'))
    p.add_argument('--empty-grasp',action='store_true',help='Keep the hand open for the held-object contrast')
    p.add_argument('--structured-task',type=Path)
    p.add_argument('--knowledge',type=Path)
    p.add_argument('--workcell',type=Path,help='Screened workcell JSON for the selected scene')
    p.add_argument('--workcell-index',type=int,default=0)
    p.add_argument('--checkpoint-dir',type=Path,default=Path('checkpoints'))
    p.add_argument('--diagnostic-reverse',action='store_true',help='Reverse the order of a raw two-object trial')
    p.add_argument('--family',choices=('transfer','sort','ordered_stow','cross_workcell'),default='transfer')
    p.add_argument('--box-size',type=float,nargs=3,metavar=('WIDTH','LENGTH','HEIGHT'))
    p.add_argument('--box-mass',type=float,default=.10)
    p.add_argument('--tabletop', help='Pick or place a catalog object on the captured desk or screened workcell')
    p.add_argument('--tabletop-task', choices=('pick', 'pick_place', 'ordered_sort'), default='pick')
    p.add_argument('--tabletop-objects', nargs='+', help='Explicit 1-2 catalog objects for tabletop tasks')
    p.add_argument('--start-offset', type=float, nargs=3, default=(0., 0., 0.), metavar=('DX', 'DY', 'DYAW'),
                   help='Robot start offset in workcell frame for situation-robustness testing')
    p.add_argument('--object-offset', type=float, nargs=2, default=(0., 0.), metavar=('OX', 'OY'),
                   help='Target object XY offset in workcell frame for situation-robustness testing')
    p.add_argument('--tabletop-preview', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--llm-config', type=Path, default=Path(__file__).resolve().parents[1]/'humanoid_skill_lab/configs/llm.json')
    p.add_argument('--bashrc', action='store_true', help='Load OpenAI worker credentials from interactive bash startup')
    p.add_argument('--vision-snapshot', type=Path, help='Optional local Qwen3-VL snapshot for perception ablation')
    p.add_argument('--output', type=Path)
    args=p.parse_args()
    wall_started=time.monotonic()
    if args.tabletop_preview and not args.tabletop:
        p.error('--tabletop-preview requires --tabletop')
    torch.set_num_threads(2);source=Path(__file__).resolve().parents[1]/'vendor/ScaleBFM';out=(args.output or Path('outputs/controller/pick')/args.run_name).resolve();out.mkdir(parents=True,exist_ok=True)
    if args.tabletop:
        from humanoid_skill_lab.integrations import tabletop
        if not args.tabletop_preview:
            from inspect import signature
            try:
                import mujoco_warp
                supports_splats='splat_position' in signature(mujoco_warp.create_render_context).parameters
            except (ImportError, AttributeError):
                supports_splats=False
            if not supports_splats:
                p.error('Tabletop picking requires the Gaussian-capable MuJoCo Warp 4.0.1 runtime')
        if (args.tabletop not in tabletop.ASSETS
                or not (args.llm_config or args.vision_snapshot or args.tabletop_preview)
                or args.transfer or args.navigate_first or args.box_size
                or args.family != 'transfer' or args.seed < 0):
            p.error('Tabletop tasks need a catalog asset, nonnegative seed and --llm-config (or --vision-snapshot ablation)')
        if not args.workcell and args.scene.resolve() != tabletop.SCENE:
            p.error('Non-office scenes require --workcell for tabletop tasks')
        args.transfer=True
        if args.workcell:
            args.splats=args.splats or (args.scene.parent/'scene.spz')
        else:
            args.splats=args.splats or tabletop.SPLATS
        if not args.scene.is_file() or (not args.tabletop_preview and not args.splats.is_file()):
            p.error('Restore the scene and its registered splat bundle')
        args.slow_grasp=True
        args.pose_servo=True
    if args.wrist_forward_offset is None:
        args.wrist_forward_offset = tabletop.ASSETS[args.tabletop].forward_offset if args.tabletop else .16
    if args.wrist_height_offset is None:
        args.wrist_height_offset = tabletop.ASSETS[args.tabletop].height_offset if args.tabletop else .035
    if args.splats and not args.transfer:
        p.error('--splats requires --transfer')
    if args.warp_physics and not args.splats:
        p.error('--warp-physics requires --splats')
    if bool(args.structured_task) != bool(args.knowledge) or (
            args.structured_task and not (args.transfer_program and args.splats)):
        p.error('Structured execution requires a task, knowledge, transfer program and head RGB-D')
    diagnostic_sequence=args.family in ('sort','ordered_stow') and not args.structured_task
    if diagnostic_sequence and not (args.transfer and args.splats and args.transfer_program):
        p.error('Multi-object diagnostics require head RGB-D and a transfer program')
    if args.diagnostic_reverse and not diagnostic_sequence:
        p.error('Diagnostic order applies to raw two-object trials')
    cross_workcell=args.family=='cross_workcell'
    if args.box_size is not None:
        if (not args.transfer or args.family not in ('transfer','cross_workcell')
                or not all(.03<=size<=.10 for size in args.box_size) or not .03<=args.box_mass<=.30):
            p.error('Box trials require a single workpiece, dimensions of 3–10 cm, and a mass of 30–300 g')
    if cross_workcell and not (args.transfer and args.splats):
        p.error('Cross-workcell execution requires head RGB-D')
    program=None
    if args.transfer_program:
        if not args.transfer:
            p.error('--transfer-program requires --transfer')
        from humanoid_skill_lab.skills.dex3_transfer import check_program
        program=check_program(json.loads(args.transfer_program.read_text()))
        if program['pick'] is not None:
            pick=program['pick']
            args.wrist_forward_offset=pick['forward_offset_m']
            args.wrist_height_offset=pick['height_offset_m']
            args.wrist_lateral_offset=pick['lateral_offset_m']
        args.slow_grasp=True
        args.pose_servo=True
    enable_pick=program is None or program['pick'] is not None
    enable_place=((args.tabletop_task in ('pick_place', 'ordered_sort')) if args.tabletop else True) and (program is None or program['place'] is not None)
    sequenced=bool(args.structured_task or diagnostic_sequence or (args.tabletop and args.tabletop_task == 'ordered_sort'))
    dispatch_pick=enable_pick and not sequenced
    dispatch_place=enable_place and not sequenced
    dispatch_walk=cross_workcell and not args.structured_task
    walk_duration=0.
    walk_seconds=0.
    lift_height=program['pick']['lift_m'] if program and enable_pick else .18
    place_clearance=program['place']['release_clearance_m'] if program and enable_place else .027
    place_lateral=program['place']['lateral_adjustment_m'] if program and enable_place else 0.
    place_forward=program['place'].get('forward_adjustment_m',0.) if program and enable_place else 0.
    carry_seconds=program['place']['carry_seconds'] if program and enable_place else 3.
    surface_fit=bool(program and enable_pick and program['pick'].get('surface_fit'))
    surface_bias_scale=float(program['pick'].get('surface_bias_scale', 0.)) if program and enable_pick else 0.
    object_overrides=program['pick'].get('object_overrides', {}) if program and enable_pick else {}
    retry=program['pick'].get('contact_retry') if program and enable_pick else None
    if retry and not args.splats:
        p.error('Contact retry requires fresh head RGB-D localization')
    configure=None
    yaw=math.pi/2
    tabletop_support_height=0.74
    tabletop_workcell_placement=None
    tabletop_trays=[]
    if args.tabletop:
        from humanoid_skill_lab.integrations.dex3_layout import Workpiece
        if args.workcell:
            workcell=json.loads(args.workcell.read_text())
            if workcell['scene_fingerprint']!=scene_fingerprint(args.scene.parent)['sha256']:
                p.error('Workcell fingerprint does not match the scene')
            if workcell['status']!='ready' or not 0<=args.workcell_index<len(workcell['selected']):
                p.error('Workcell screening found no cleared starts')
            tabletop_workcell_placement=workcell['selected'][args.workcell_index]
        layout_info=tabletop.task_layout(
            args.seed,
            args.tabletop_task,
            workcell_placement=tabletop_workcell_placement,
            start_offset_se2=args.start_offset,
            object_offset_xy=args.object_offset,
        )
        root=layout_info['robot']
        args.root_x,args.root_y,args.root_height=root
        yaw=layout_info['yaw']
        table_rotation=layout_info['table_rotation']
        workcell_origin=layout_info['workcell_origin']
        tabletop_support_height=layout_info['support_height']
        tabletop_trays=layout_info['trays']
        if args.tabletop_objects:
            names=list(args.tabletop_objects)
            if len(names) < 2:
                names.append(next(name for name in tabletop.ASSETS if name not in names))
            if any(name not in tabletop.ASSETS for name in names) or len(set(names)) != len(names):
                p.error('--tabletop-objects must list distinct catalog assets')
        else:
            names=[args.tabletop, next(name for name in tabletop.ASSETS if name != args.tabletop)]
        names=names[:2]
        props=list(zip(names, layout_info['objects']))
        args.block_x,args.block_y=props[0][1][:2]
        pieces=[]
        for idx, (name, position) in enumerate(props):
            if args.tabletop_task == 'pick_place' and idx == 0:
                tray_name, tray_pos = tabletop_trays[0]
                pieces.append(Workpiece(name, tray_name, f'env_pick_{name}', f'env_pick_{name}_free',
                                        f'{name}_surface', f'env_tabletop_{tray_name}', position, tray_pos, name, tray_name))
            elif args.tabletop_task == 'ordered_sort':
                tray_name, tray_pos = tabletop_trays[idx]
                pieces.append(Workpiece(name, tray_name, f'env_pick_{name}', f'env_pick_{name}_free',
                                        f'{name}_surface', f'env_tabletop_{tray_name}', position, tray_pos, name, tray_name))
            else:
                surface_label = 'workcell_table' if args.workcell else 'office_desk'
                pieces.append(Workpiece(name, surface_label, f'env_pick_{name}', f'env_pick_{name}_free',
                                        f'{name}_surface', 'env_calibrated_desk_top', position, position, name, 'desk'))
        active=pieces[0]
        destination=active.destination
        walk_delta=np.zeros(3)
        base_goal=None
        args.seconds=max(args.seconds, 27.+carry_seconds if enable_place else 19.)
        hidden_obj = active.name if args.hide_marker == 'block' else None
        hidden_tray = active.target if args.hide_marker == 'destination' and active.target in tabletop.TRAYS else None
        def configure(spec):
            tabletop.configure(
                spec, props, out, hidden_obj,
                trays=tabletop_trays, hidden_tray=hidden_tray,
                workcell_origin=workcell_origin if args.workcell else None,
                table_rotation=table_rotation if args.workcell else None,
            )
    elif args.transfer:
        from humanoid_skill_lab.integrations.dex3_layout import (
            WORKCELL_SEPARATION_M,add_workcell,screen_held_route,workpieces,
        )
        if args.navigate_first:
            p.error('--transfer starts in the workcell')
        if args.workcell:
            workcell=json.loads(args.workcell.read_text())
            if workcell['scene_fingerprint']!=scene_fingerprint(args.scene.parent)['sha256']:
                p.error('Workcell fingerprint does not match the scene')
            if workcell['status']!='ready' or not 0<=args.workcell_index<len(workcell['selected']):
                p.error('Workcell screening found no cleared starts')
            placement=workcell['selected'][args.workcell_index]
            args.root_x,args.root_y,args.root_height=placement['position']
            yaw=placement['yaw']
        else:
            args.root_x,args.root_y=5.16,.88
        workcell_origin=np.array([args.root_x,args.root_y,0])
        table_rotation=Rotation.from_euler('z',yaw-math.pi/2)
        if cross_workcell:
            scene_manifest=json.loads((args.scene.parent/'manifest.json').read_text())
            route_clearance=screen_held_route(args.scene,scene_manifest,workcell_origin,table_rotation)
            walk_delta=table_rotation.apply([WORKCELL_SEPARATION_M,0,0])
            carry=program.get('carry') if program else None
            if args.structured_task and carry is None:
                p.error('Cross-workcell planning requires a versioned carry action')
            carry=carry or {'speed_m_s':.12,'settle_seconds':2.}
            walk_seconds=WORKCELL_SEPARATION_M/carry['speed_m_s']
            walk_duration=walk_seconds+carry['settle_seconds']
            args.slow_grasp=True
            args.pose_servo=True
        else:
            walk_delta=np.zeros(3)
        base_goal=workcell_origin[:2]+walk_delta[:2] if cross_workcell else None
        if not np.isfinite([*args.source_offset,*args.destination_offset]).all() or max(
                abs(value) for value in (*args.source_offset,*args.destination_offset))>.035:
            p.error('Workcell offsets are limited to 3.5 cm per axis')
        pieces=workpieces(workcell_origin,table_rotation,args.source_offset,args.destination_offset,args.family)
        if args.box_size is not None:
            from dataclasses import replace
            pieces[0]=replace(pieces[0],name='box')
        active=pieces[0]
        destination=active.destination
        args.block_x,args.block_y=active.source[:2]
        minimum_seconds=25.+carry_seconds+walk_duration if enable_place else 19.+walk_duration
        args.seconds=max(args.seconds,minimum_seconds)
        def configure(spec):
            add_workcell(spec,pieces,workcell_origin,table_rotation,args.family,args.hide_marker,
                         box_size=args.box_size,box_mass=args.box_mass)
    robotdir=source/'ScaleBridge/scalebridge/data/robot/g1_29dof'
    if args.tabletop_preview:
        from types import SimpleNamespace
        policy=SimpleNamespace(metadata=json.loads((args.checkpoint_dir/'scalebfm_m_metadata.json').read_text()))
    else:
        policy=ScaleBFM(source,args.checkpoint_dir/'scalebfm_m.pt',args.checkpoint_dir/'scalebfm_m_metadata.json',robotdir/'g1_29dof.xml',out,device=args.device)
    m=build_robot_scene(robotdir/'g1_29dof_dex3.xml',args.scene,out/'g1_dex3_scene.xml',head_camera=True,configure=configure,realistic_robot=bool(args.splats));d=mujoco.MjData(m);state=RobotState(m,policy.metadata)
    rootqa=state.root_qadr;rootva=state.root_vadr;heading=Rotation.from_euler('z',yaw)
    manifest=json.loads((args.scene.parent/'manifest.json').read_text())
    startroot=[*manifest['navigation']['start'],.76] if args.navigate_first else [args.root_x,args.root_y,args.root_height]
    startquat=[1,0,0,0] if args.navigate_first else heading.as_quat(scalar_first=True)
    d.qpos[rootqa:rootqa+3]=startroot;d.qpos[rootqa+3:rootqa+7]=startquat;d.qpos[state.qadr]=policy.metadata['default_dof_pos']
    if args.tabletop:
        blockid=m.body(active.body).id
        try:
            tabletop.settle(
                m,d,pieces,rootqa,state.qadr,
                workcell_origin=workcell_origin if args.workcell else None,
                table_rotation=table_rotation if args.workcell else None,
            )
        except ValueError as error:
            (out/'metrics.json').write_text(json.dumps(dict(
                success=False,first_failed_gate='placement',detail=str(error),
                object=args.tabletop,seed=args.seed),indent=2)+'\n')
            print(json.dumps(dict(success=False,first_failed_gate='placement',detail=str(error),
                                  object=args.tabletop,seed=args.seed),indent=2))
            return
        if args.tabletop_preview:
            print(json.dumps(dict(task='pick',object=args.tabletop,surface='office_desk',
                                  scene=str(args.scene),seed=args.seed,placement_verified_at_reset=True,
                                  robot_position_m=root.tolist(),
                                  settled_positions_m={item.name:d.body(item.body).xpos.tolist()
                                                       for item in pieces}),indent=2))
            return
    else:
        blockjoint=m.joint('env_test_block_free').id;blockqa=m.jnt_qposadr[blockjoint];blockid=m.body('env_test_block').id
        d.qpos[blockqa:blockqa+3]=[args.block_x,args.block_y,.716 if args.transfer else .766];d.qpos[blockqa+3:blockqa+7]=[1,0,0,0]
        if args.transfer:
            for item in pieces:
                address=m.jnt_qposadr[m.joint(item.joint).id]
                d.qpos[address:address+3]=item.source
                d.qpos[address+3:address+7]=[1,0,0,0]
                if args.box_size is not None:
                    d.qpos[address+2]=.691+args.box_size[2]/2
                    d.qpos[address+3:address+7]=table_rotation.as_quat(scalar_first=True)
    # Explicit finger indexing; adding hand joints does not shift the BFM channels.
    fingerjoints=[i for i in range(m.njnt) if (m.joint(i).name or '').startswith(('left_hand_','right_hand_'))]
    fingers={m.joint(j).name:j for j in fingerjoints};actuators={int(m.actuator_trnid[i,0]):i for i in range(m.nu)}
    desired_closed={'right_hand_thumb_0_joint':0.,'right_hand_thumb_1_joint':-.8,'right_hand_thumb_2_joint':-1.5,'right_hand_middle_0_joint':1.,'right_hand_middle_1_joint':1.2,'right_hand_index_0_joint':1.,'right_hand_index_1_joint':1.2}
    mujoco.mj_forward(m,d);initial_pos=d.xpos[state.selected_bodies].copy();initial_quat=d.xquat[state.selected_bodies].copy();initial_root=d.qpos[rootqa:rootqa+3].copy();initial_prop=d.xpos[blockid].copy()
    wristidx=policy.metadata['selected_body_names'].index('right_wrist_yaw_link');wristid=m.body('right_wrist_yaw_link').id
    # Right palm faces down, with the fingers extending toward +Y.
    grasp_rotation=Rotation.from_matrix(np.array([[0,0,-1],[1,0,0],[0,-1,0]]))
    if args.transfer:
        grasp_rotation=table_rotation*grasp_rotation
    slerp=Slerp([0,1],Rotation.from_quat(np.array([initial_quat[wristidx],grasp_rotation.as_quat(scalar_first=True)]),scalar_first=True))
    def item_grasp_offset(item_name):
        if args.tabletop:
            ov = object_overrides.get(item_name, {})
            fwd = ov.get('forward_offset_m', program['pick']['forward_offset_m'] if (program and program['pick'] is not None) else tabletop.ASSETS[item_name].forward_offset)
            hgt = ov.get('height_offset_m', program['pick']['height_offset_m'] if (program and program['pick'] is not None) else tabletop.ASSETS[item_name].height_offset)
            lat = ov.get('lateral_offset_m', program['pick']['lateral_offset_m'] if (program and program['pick'] is not None) else args.wrist_lateral_offset)
            return table_rotation.apply(np.array([lat, -fwd, hgt]))
        return grasp_offset.copy()

    grasp_offset=np.array([args.wrist_lateral_offset,-args.wrist_forward_offset,args.wrist_height_offset])
    if args.transfer:
        grasp_offset=table_rotation.apply(grasp_offset)
    grasp_wrist=initial_prop+grasp_offset
    attempt_offset=item_grasp_offset(active.name) if args.tabletop else grasp_offset.copy()
    retry_events=[]
    retry_ticks=0
    attempted_retry=False
    retry_delay=750
    perception_calls=0
    perception_latency_s=0.
    camera=None
    visual_observations=[]
    camera_frames=[]
    cycle_start=0
    if args.transfer:
        place_offset=grasp_offset+table_rotation.apply([place_lateral,place_forward,place_clearance])
        place_wrist=destination+place_offset
        body_ids={item.name:m.body(item.body).id for item in pieces}
        goal_ids={item.name:m.geom(item.pad_geom).id for item in pieces}
        velocity_ids={item.name:m.jnt_dofadr[m.joint(item.joint).id] for item in pieces}
        by_body={body:name for name,body in body_ids.items()}
        samples={item.name:{key:[] for key in ('position','base_xy','hand_contact','thumb_contact',
                                              'destination_contact','speed','angular_speed','collision')}
                 for item in pieces}
        if args.box_size is not None:
            samples[active.name]['inside_destination']=[]
            box_half_size=np.asarray(args.box_size)/2
            pad_basis=table_rotation.as_matrix().T
    if args.splats:
        from PIL import Image
        from humanoid_skill_lab.perception.dex3_workcell import locate_marker
        from humanoid_skill_lab.perception.warp_scene import WarpSceneCamera, registered_splats
        camera=WarpSceneCamera(m,d,'head_rgbd',registered_splats(args.splats,manifest['worldlabs_native_to_sim']),
                               rgb_groups=(0,1,2),depth_groups=(0,1,2,5),
                               contact_capacity=256 if args.warp_physics else None,
                               constraint_capacity=1024 if args.warp_physics else None)
        grasp_wrist=place_wrist=None
    path=None;pick_start=0.;navigation_error=None;navigation_success=not args.navigate_first;pick_initialized=not args.navigate_first
    nav_initial_pos=initial_pos.copy();nav_initial_quat=initial_quat.copy()
    if args.navigate_first:
        from scene_reconstruction.navigation import collision_grid,plan
        sm=mujoco.MjModel.from_xml_path(str(args.scene));sd=mujoco.MjData(sm)
        for _ in range(2000):mujoco.mj_step(sm,sd)
        grid=collision_grid(sm,sd,manifest['dimensions'],radius=.32)
        path=plan(grid,initial_root[:2],[args.root_x,args.root_y]);arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        navigation_end=2.+arc[-1]/args.navigation_speed+2.;pick_start=navigation_end+2.
    rows=[];frames=[];states=[];servo_rows=[];root_correction=np.zeros(3);wrist_correction=np.zeros(3);renderer=None;fall=False;max_prop_height=float(initial_prop[2]);contact_frames=0;lift_contact_frames=0;contact_parts=set();force=np.zeros(6);environment_contacts={'navigation':{},'manipulation':{}}
    if args.video:
        for name in ['env_wall_entry_left','env_wall_entry_right','env_entry_lintel','env_ceiling_visual','env_wall_front_observed','env_wall_entry_front','env_photo_cutaway_ceiling','env_photo_cutaway_front']:
            bid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,name)
            if bid<0:continue
            a=m.body_geomadr[bid];m.geom_rgba[a:a+m.body_geomnum[bid],3]=0
        renderer=mujoco.Renderer(m,height=600,width=800)
    def walk_shift(t):
        if not dispatch_walk:
            return np.zeros(3)
        return walk_delta*np.clip((t-17.)/walk_seconds,0,1)

    def targets(t):
        if args.navigate_first and (t<pick_start or not pick_initialized):
            distance=min(max(0,t-2)*args.navigation_speed,arc[-1]);xy=np.array([np.interp(distance,arc,path[:,j]) for j in range(2)])
            ahead=min(distance+.20,arc[-1]);behind=max(0,distance-.10)
            tangent=np.array([np.interp(ahead,arc,path[:,j])-np.interp(behind,arc,path[:,j]) for j in range(2)])
            yaw=math.atan2(tangent[1],tangent[0]) if np.linalg.norm(tangent)>1e-6 else math.pi/2
            if t>=2.+arc[-1]/args.navigation_speed:yaw=math.pi/2
            pos=nav_initial_pos.copy();pos[:,:2]+=xy-initial_root[:2]
            pos[0,2]=.76+np.clip((t-navigation_end)/2.,0,1)*(args.root_height-.76)
            quat=(Rotation.from_euler('z',yaw)*Rotation.from_quat(nav_initial_quat,scalar_first=True)).as_quat(scalar_first=True)
            return pos,quat,0.,0
        t-=pick_start+(cycle_start+retry_ticks)*.02
        pos=initial_pos.copy();quat=initial_quat.copy()
        if t<2 or not dispatch_pick or grasp_wrist is None:return pos,quat,0.,0
        pregrasp=grasp_wrist+[0,0,.12]
        reach_end,hold_end,descend_end,close_end=(7.,9.,12.,14.) if args.slow_grasp else (5.,5.,7.,9.)
        blend=np.clip((t-2)/(reach_end-2),0,1);pos[wristidx]=(1-blend)*initial_pos[wristidx]+blend*pregrasp
        quat[wristidx]=slerp([blend]).as_quat(scalar_first=True)[0]
        if t>hold_end:pos[wristidx]=pregrasp+np.clip((t-hold_end)/(descend_end-hold_end),0,1)*(grasp_wrist-pregrasp)
        close=float(np.clip((t-descend_end)/(close_end-descend_end),0,1))
        if t>close_end:pos[wristidx]=grasp_wrist+[0,0,lift_height*np.clip((t-close_end)/3,0,1)]
        pos+=walk_shift(t)
        if args.transfer and dispatch_place and place_wrist is not None:
            carry_start=close_end+3+walk_duration
            approach_seconds=min(.5,carry_seconds) if cross_workcell else carry_seconds
            carry=float(np.clip((t-carry_start)/approach_seconds,0,1))
            carry_end=carry_start+approach_seconds
            lowering_seconds=1.25 if cross_workcell else 2.
            if t>carry_start:
                hover=(grasp_wrist+walk_delta)*(1-carry)+place_wrist*carry
                pos[wristidx]=hover+[0,0,lift_height*(1-np.clip((t-carry_end)/lowering_seconds,0,1))]
            release_start=carry_end+lowering_seconds
            release_duration=.6 if cross_workcell else 1.5
            release=float(np.clip((t-release_start)/release_duration,0,1))
            close*=1-release
            if cross_workcell:
                retreat=np.clip((t-release_start-.24)/1.3,0,1)
                pos[wristidx]+=table_rotation.apply([0,-.055,.14])*retreat
            else:
                pos[wristidx,2]+=.13*np.clip((t-release_start-1.5)/2,0,1)
        return pos,quat,close,2
    def simulate():
        nonlocal initial_pos,initial_quat,navigation_error,navigation_success,pick_initialized,slerp
        nonlocal root_correction,wrist_correction,grasp_wrist,place_wrist
        nonlocal max_prop_height,contact_frames,lift_contact_frames,fall
        nonlocal retry_ticks,attempted_retry,attempt_offset,perception_calls,perception_latency_s
        pad_observations=[]
        grip_offsets=[]
        cube_surfaces={}
        pad_surfaces={}
        tabletop_seen_map={}
        cycles=len(pieces) if (args.transfer and (not args.tabletop or args.tabletop_task=='ordered_sort')) else 1
        nominal_steps=round(args.seconds/.02)
        for step in range(round((args.seconds*cycles+pick_start)/.02)+(cycles*retry_delay if retry else 0)):
            t=step*.02
            tick=step-cycle_start-retry_ticks
            if retry and not sequenced and tick>=nominal_steps:
                break
            elapsed=tick*.02
            if (retry and not attempted_retry and not args.empty_grasp and dispatch_pick
                    and grasp_wrist is not None and tick==850
                    and not all(samples[active.name]['thumb_contact'][-6:])):
                attempted_retry=True
                retry_ticks=retry_delay
                tick-=retry_delay
                elapsed=tick*.02
                initial_pos[wristidx]=d.xpos[wristid]
                initial_quat[wristidx]=d.xquat[wristid]
                slerp=Slerp([0,1], Rotation.from_quat(
                    [initial_quat[wristidx],grasp_rotation.as_quat(scalar_first=True)], scalar_first=True))
                wrist_correction=np.zeros(3)
                base_off=item_grasp_offset(active.name) if args.tabletop else grasp_offset
                attempt_offset=base_off+table_rotation.apply(
                    [0,-retry['setback_delta_m'],retry['height_delta_m']])
                cube_surfaces.pop(active.name,None)
                grasp_wrist=None
                retry_events.append({'object':active.name,'time_s':t,'reason':'lost_opposed_contact'})
            elif (retry and attempted_retry and tick==850 and not sequenced
                  and not all(samples[active.name]['thumb_contact'][-6:])):
                break
            closing_start=9. if args.slow_grasp else 5.
            approaching=elapsed<closing_start and tick%15==0
            transporting=args.transfer and enable_place and (17. if args.slow_grasp else 12.)<=elapsed<21.+walk_duration and step%30==0
            boundary=sequenced and tick in (849,nominal_steps-1)
            tabletop_ticks=(10, 45, 100, 225, 460, 750, 900, 1150, 1300) if enable_place else (10, 100, 225, 460, 750, 900)
            if args.tabletop and (tick in tabletop_ticks or (sequenced and tick in (849, nominal_steps-1))):
                from humanoid_skill_lab.perception.tabletop import ground
                if not args.warp_physics:
                    camera.update_kinematics(d)
                rgb,depth=camera.render()
                view=d.camera('head_rgbd')
                image=out/f'head_{step:04d}.png'
                Image.fromarray(rgb).save(image)
                depth_path=out/f'head_{step:04d}_depth_m.npy'
                np.save(depth_path,depth)
                camera_frames.append(dict(time_s=float(d.time),rgb=image.name,depth=depth_path.name,
                                          position_m=view.xpos.tolist(),rotation=view.xmat.tolist(),
                                          fovy_deg=float(m.cam_fovy[camera.camera])))
                can_observe_obj = (not attempted_retry and tick in (10, 100, 225)) or (attempted_retry and tick == 225)
                if can_observe_obj and grasp_wrist is None:
                    asset = tabletop.ASSETS[active.name]
                    depth_bias = surface_bias_scale * min(asset.dimensions[:2]) / 2.0
                    t0 = time.monotonic()
                    seen=ground(image,rgb,depth,view,m.cam_fovy[camera.camera],
                                asset.label or active.name,tabletop_support_height,asset.color,
                                out/f'vision_{step:04d}_{active.name}',
                                llm_config=args.llm_config,bashrc=args.bashrc,
                                inherit_credentials=not args.bashrc,snapshot=args.vision_snapshot,
                                depth_bias_m=depth_bias)
                    perception_calls += 1
                    perception_latency_s += time.monotonic() - t0
                    if seen is not None:
                        point,observed_yaw=seen
                        point[2]=tabletop_support_height+asset.dimensions[2]/2
                        grasp_wrist=point+attempt_offset
                        if asset.align_to_major_axis:
                            alignment=(observed_yaw-yaw+np.pi/2)%np.pi-np.pi/2
                            alignment=np.clip(alignment,-.10,.10)
                            oriented=Rotation.from_euler('z',alignment)*grasp_rotation
                            slerp=Slerp([0,1],Rotation.from_quat(
                                [initial_quat[wristidx],oriented.as_quat(scalar_first=True)],scalar_first=True))
                        tabletop_seen_map[active.block_marker]=point.tolist()
                        visual_observations.append(dict(time_s=t,object=active.name,center_m=point.tolist(),yaw_rad=observed_yaw,
                                                        **{active.block_marker:point.tolist(),**tabletop_seen_map}))
                if enable_place and place_wrist is None and active.target in tabletop.TRAYS and tick in (10, 100, 225):
                    tray_spec = tabletop.TRAYS[active.target]
                    t0 = time.monotonic()
                    seen_tray = ground(image,rgb,depth,view,m.cam_fovy[camera.camera],
                                       tray_spec['label'],tabletop_support_height,tray_spec['color'],
                                       out/f'vision_{step:04d}_{active.target}',
                                       llm_config=args.llm_config,bashrc=args.bashrc,
                                       inherit_credentials=not args.bashrc,snapshot=args.vision_snapshot,
                                       target_kind='region')
                    perception_calls += 1
                    perception_latency_s += time.monotonic() - t0
                    if seen_tray is not None:
                        tpoint, _ = seen_tray
                        tpoint[2] = tabletop_support_height + 0.008
                        asset = tabletop.ASSETS[active.name]
                        base_off = item_grasp_offset(active.name)
                        place_wrist = (tpoint + np.array([0., 0., asset.dimensions[2]/2])
                                       + base_off + table_rotation.apply([place_lateral, place_forward, place_clearance]))
                        tabletop_seen_map[active.pad_marker] = tpoint.tolist()
                        visual_observations.append(dict(time_s=t,destination=active.target,center_m=tpoint.tolist(),
                                                        **{active.pad_marker:tpoint.tolist(),**tabletop_seen_map}))
                if args.structured_task and step == 45:
                    for extra_item in pieces:
                        if extra_item.block_marker not in tabletop_seen_map:
                            asset = tabletop.ASSETS[extra_item.name]
                            t0 = time.monotonic()
                            seen_extra = ground(image,rgb,depth,view,m.cam_fovy[camera.camera],
                                                asset.label or extra_item.name,tabletop_support_height,asset.color,
                                                out/f'vision_{step:04d}_{extra_item.name}',
                                                llm_config=args.llm_config,bashrc=args.bashrc,
                                                inherit_credentials=not args.bashrc,snapshot=args.vision_snapshot)
                            perception_calls += 1
                            perception_latency_s += time.monotonic() - t0
                            if seen_extra is not None:
                                epoint, _ = seen_extra
                                tabletop_seen_map[extra_item.block_marker] = epoint.tolist()
                        if extra_item.target in tabletop.TRAYS and extra_item.pad_marker not in tabletop_seen_map:
                            tray_spec = tabletop.TRAYS[extra_item.target]
                            t0 = time.monotonic()
                            seen_etray = ground(image,rgb,depth,view,m.cam_fovy[camera.camera],
                                                tray_spec['label'],tabletop_support_height,tray_spec['color'],
                                                out/f'vision_{step:04d}_{extra_item.target}',
                                                llm_config=args.llm_config,bashrc=args.bashrc,
                                                inherit_credentials=not args.bashrc,snapshot=args.vision_snapshot,
                                                target_kind='region')
                            perception_calls += 1
                            perception_latency_s += time.monotonic() - t0
                            if seen_etray is not None:
                                etpoint, _ = seen_etray
                                tabletop_seen_map[extra_item.pad_marker] = etpoint.tolist()
                    if tabletop_seen_map:
                        visual_observations.append(dict(time_s=t, **tabletop_seen_map))
                elif sequenced and tabletop_seen_map:
                    visual_observations.append(dict(time_s=t, **tabletop_seen_map))
            if camera and not args.tabletop and (approaching or transporting or boundary):
                if not args.warp_physics:
                    camera.update_kinematics(d)
                rgb,depth=camera.render()
                view=d.camera('head_rgbd')
                marker_origins={marker:workcell_origin+offset
                                for item in pieces for marker,offset in (
                                    (item.block_marker,walk_shift(elapsed)),(item.pad_marker,walk_delta))}
                points={marker:locate_marker(rgb,depth,view.xpos,view.xmat,m.cam_fovy[camera.camera],marker,
                                             workcell=(origin,table_rotation))
                        for marker,origin in marker_origins.items()}
                if approaching and points[active.block_marker] is not None:
                    block_point=points[active.block_marker]
                    if surface_fit:
                        fitted=locate_marker(rgb,depth,view.xpos,view.xmat,m.cam_fovy[camera.camera],
                                             active.block_marker,workcell=(workcell_origin,table_rotation),
                                             resting_cube=True,workpiece_size=args.box_size)
                        if fitted is not None:
                            cube_surfaces.setdefault(active.name,[]).append(fitted)
                        recent=cube_surfaces.get(active.name,[])[-5:]
                        block_point=np.median(recent,axis=0) if recent else None
                    if block_point is not None:
                        half_height=.025 if args.box_size is None else args.box_size[2]/2
                        grasp_wrist=block_point+attempt_offset-[0,0,half_height]
                if points[active.pad_marker] is not None and elapsed<18.+walk_duration:
                    if cross_workcell:
                        fitted=locate_marker(rgb,depth,view.xpos,view.xmat,m.cam_fovy[camera.camera],active.pad_marker,
                                             workcell=(workcell_origin+walk_delta,table_rotation),full_pad=True)
                        if fitted is not None:
                            pad_observations.append(fitted)
                    else:
                        point=points[active.pad_marker]
                        if surface_fit:
                            fitted=locate_marker(rgb,depth,view.xpos,view.xmat,m.cam_fovy[camera.camera],
                                                 active.pad_marker,workcell=(workcell_origin,table_rotation),
                                                 full_pad=True)
                            if fitted is not None:
                                pad_surfaces.setdefault(active.name,[]).append(fitted)
                            recent=pad_surfaces.get(active.name,[])[-5:]
                            point=np.median(recent,axis=0) if recent else None
                        if point is not None:
                            candidate=point+place_offset
                            if approaching or place_wrist is None or np.linalg.norm(candidate-place_wrist)<.025:
                                place_wrist=candidate
                if cross_workcell and 17.+walk_seconds-.9<=elapsed<=17.+walk_duration:
                    block=points[active.block_marker]
                    if block is not None:
                        half_height=.025 if args.box_size is None else args.box_size[2]/2
                        wrist_to_block=d.xpos[wristid]-(block-[0,0,half_height])
                        if np.linalg.norm(wrist_to_block-grasp_offset)<.09:
                            grip_offsets.append(wrist_to_block)
                if cross_workcell and pad_observations:
                    pad=np.median(pad_observations[-5:],axis=0)
                    held_offset=np.median(grip_offsets[-3:],axis=0) if grip_offsets else grasp_offset
                    place_wrist=pad+held_offset+table_rotation.apply([place_lateral,place_forward,place_clearance])
                visual_observations.append(dict(time_s=t,**{key:value.tolist() if value is not None else None for key,value in points.items()}))
                Image.fromarray(rgb).save(out/f'head_{step:04d}.png')
                np.save(out/f'head_{step:04d}_depth_m.npy',depth)
            if args.navigate_first and t>=pick_start and not pick_initialized:
                navigation_error=float(np.linalg.norm(d.qpos[rootqa:rootqa+2]-path[-1]));navigation_success=navigation_error<.15
                if not navigation_success:break
                initial_pos=d.xpos[state.selected_bodies].copy();initial_quat=d.xquat[state.selected_bodies].copy()
                initial_pos[0]=[*path[-1],args.root_height];initial_quat[0]=heading.as_quat(scalar_first=True)
                slerp=Slerp([0,1],Rotation.from_quat(np.array([initial_quat[wristidx],grasp_rotation.as_quat(scalar_first=True)]),scalar_first=True))
                pick_initialized=True
            pos,quat,close,mode=targets(t)
            rp=d.qpos[rootqa:rootqa+3].copy();rr=Rotation.from_quat(d.qpos[rootqa+3:rootqa+7],scalar_first=True)
            future=[targets(t+k*.02) for k in policy.metadata['future_idx']]
            futurepos=np.array([x[0] for x in future]);futurequat=np.array([x[1] for x in future])
            if args.pose_servo and t>=pick_start:
                root_error=np.array([args.root_x,args.root_y,args.settled_root_height])+walk_shift(elapsed)-rp
                root_correction=np.clip(root_correction+.6*root_error*.02,-.10,.10)
                futurepos[:,0]+=root_correction
                reach_end=7. if args.slow_grasp else 5.
                if elapsed-pick_start>reach_end+.25:
                    wrist_error=pos[wristidx]-d.xpos[wristid]
                    wrist_correction=np.clip(wrist_correction+.8*wrist_error*.02,-.10,.10)
                    futurepos[:,wristidx]+=wrist_correction
                servo_rows.append(np.r_[t,root_correction,wrist_correction])
            localpos=rr.inv().apply((futurepos-rp).reshape(-1,3)).reshape(futurepos.shape);localquat=(rr.inv()*Rotation.from_quat(futurequat.reshape(-1,4),scalar_first=True)).as_quat(scalar_first=True).reshape(futurequat.shape)
            target,_=policy.act(d.qpos[rootqa+3:rootqa+7],d.qvel[rootva+3:rootva+6],d.qpos[state.qadr],d.qvel[state.vadr],localpos,localquat,mode)
            current_parts=set();collision=0.
            if args.transfer:
                hand_parts={item.name:set() for item in pieces}
                destination_contacts={item.name:False for item in pieces}
            for _ in range(4):
                state.apply_pd(d,target)
                for name,j in fingers.items():
                    finger_close=close
                    if cross_workcell and dispatch_place and ('middle' in name or 'index' in name):
                        release_at=17.+walk_duration+min(.5,carry_seconds)+1.25
                        if elapsed>=release_at:
                            finger_close=max(close,1.-np.clip((elapsed-release_at-.8)/.6,0,1))
                    a=actuators[j];q=m.jnt_qposadr[j];v=m.jnt_dofadr[j];goal=desired_closed.get(name,0)*finger_close
                    if args.empty_grasp and (args.tabletop or elapsed<17.):
                        goal=0.
                    torque=6*(goal-d.qpos[q])-.15*d.qvel[v];lo,hi=m.actuator_ctrlrange[a];d.ctrl[a]=np.clip(torque,lo,hi)
                if args.warp_physics:
                    camera.data.ctrl.assign(d.ctrl.astype(np.float32)[None])
                    camera.mjw.step(camera.model,camera.data)
                    camera.mjw.get_data_into(d,m,camera.data)
                else:
                    mujoco.mj_step(m,d)
                for ci,c in enumerate(d.contact):
                    bodies=[m.geom_bodyid[geom] for geom in c.geom]
                    body_names=[m.body(b).name or '' for b in bodies]
                    if args.transfer:
                        mujoco.mj_contactForce(m,d,ci,force)
                        for index,body in enumerate(bodies):
                            if body not in by_body:
                                continue
                            item_name=by_body[body]
                            if goal_ids[item_name] in c.geom and force[0]>.05:
                                destination_contacts[item_name]=True
                            other_name=body_names[1-index]
                            if other_name.startswith(('right_hand_','left_hand_')) and force[0]>.05:
                                hand_parts[item_name].add(other_name)
                        scene_pair=[b==0 or name.startswith('env_') for b,name in zip(bodies,body_names)]
                        if scene_pair[0]!=scene_pair[1]:
                            robot_body=body_names[scene_pair.index(False)]
                            scene_geom=m.geom(c.geom[scene_pair.index(True)]).name
                            allowed_floor=scene_geom.startswith('env_floor') and 'ankle_roll' in robot_body
                            allowed_grasp=body_ids[active.name] in bodies and robot_body.startswith('right_hand_')
                            if not (allowed_floor or allowed_grasp):
                                collision=max(collision,float(force[0]))
                    env=[name for name in body_names if name.startswith('env_')]
                    if len(env)==1 and not env[0].startswith('env_floor') and env[0]!='env_test_block':
                        mujoco.mj_contactForce(m,d,ci,force)
                        if force[0]>1.:
                            phase='navigation' if t<pick_start else 'manipulation';key=' / '.join(body_names)
                            record=environment_contacts[phase].setdefault(key,dict(peak_force_n=0.,normal_impulse_ns=0.))
                            record['peak_force_n']=max(record['peak_force_n'],float(force[0]));record['normal_impulse_ns']+=float(force[0]*m.opt.timestep)
                    current_block=body_ids[active.name] if args.transfer else blockid
                    if current_block not in bodies:continue
                    other=bodies[1] if bodies[0]==current_block else bodies[0];name=m.body(other).name or ''
                    if not name.startswith('right_hand_'):continue
                    mujoco.mj_contactForce(m,d,ci,force)
                    if force[0]>.05:current_parts.add(name)
            prop=d.xpos[body_ids[active.name] if args.transfer else blockid].copy()
            height=float(prop[2]);max_prop_height=max(max_prop_height,height)
            if current_parts:contact_frames+=1;contact_parts.update(current_parts)
            if height>.88 and current_parts:lift_contact_frames+=1
            up=float(d.xmat[m.body('pelvis').id].reshape(3,3)[2,2]);error=float(np.linalg.norm(d.xpos[wristid]-pos[wristidx]))
            rows.append(np.r_[d.time,d.qpos[rootqa:rootqa+3],d.xpos[wristid],pos[wristidx],prop,error,len(current_parts),close])
            states.append(d.qpos.copy())
            if args.transfer:
                for item in pieces:
                    telemetry=samples[item.name]
                    velocity=velocity_ids[item.name]
                    parts=hand_parts[item.name]
                    right={name for name in parts if name.startswith('right_hand_')}
                    telemetry['position'].append(d.xpos[body_ids[item.name]].copy())
                    telemetry['base_xy'].append(d.qpos[rootqa:rootqa+2].copy())
                    telemetry['hand_contact'].append(bool(parts))
                    telemetry['thumb_contact'].append(any('thumb' in name for name in right) and any('thumb' not in name for name in right))
                    telemetry['destination_contact'].append(destination_contacts[item.name])
                    telemetry['speed'].append(float(np.linalg.norm(d.qvel[velocity:velocity+3])))
                    telemetry['angular_speed'].append(float(np.linalg.norm(d.qvel[velocity+3:velocity+6])))
                    telemetry['collision'].append(collision)
                    if args.box_size is not None:
                        body=body_ids[item.name]
                        center=pad_basis@(d.xpos[body]-item.destination)
                        extent=np.abs(pad_basis@d.xmat[body].reshape(3,3))@box_half_size
                        telemetry['inside_destination'].append(
                            bool(np.all(np.abs(center[:2])+extent[:2]<=[.065,.07])))
            if renderer is not None:
                video_camera=mujoco.MjvCamera()
                if t<pick_start:video_camera.lookat=[3.2,2.2,.65];video_camera.distance=6.2;video_camera.azimuth=95;video_camera.elevation=-52
                else:video_camera.lookat=[args.block_x,args.block_y-.08,.80];video_camera.distance=1.55;video_camera.azimuth=-30;video_camera.elevation=-25
                renderer.update_scene(d,camera=video_camera);frames.append(renderer.render().copy())
            if d.qpos[rootqa+2]<.20 or up<.25 or not np.isfinite(d.qpos).all():fall=True;break
            if args.transfer and collision>150:
                break
            yield step+1
    composition=None
    task_spec=json.loads(args.structured_task.read_text()) if args.structured_task else None
    try:
        simulation=simulate()
        if sequenced:
            from humanoid_skill_lab.symbolic.dex3_execution import execute_transfer

            last_step=0
            started=False

            def advance_until(limit, *, wait_for_grasp=False):
                nonlocal last_step
                for last_step in simulation:
                    if last_step>=limit+retry_ticks:
                        if (wait_for_grasp and retry and not attempted_retry and grasp_wrist is not None
                                and not args.empty_grasp and not all(samples[active.name]['thumb_contact'][-6:])):
                            continue
                        return not fall
                return False

            def invoke_phase(skill,item):
                nonlocal dispatch_pick,dispatch_place,dispatch_walk
                nonlocal active,cycle_start,initial_pos,initial_quat,grasp_wrist,place_wrist,slerp
                nonlocal wrist_correction,started
                nonlocal retry_ticks,attempted_retry,attempt_offset
                if skill=='pick':
                    if started:
                        cycle_start=last_step
                        initial_pos=d.xpos[state.selected_bodies].copy()
                        initial_pos[0]=initial_root
                        initial_quat=d.xquat[state.selected_bodies].copy()
                        slerp=Slerp([0,1],Rotation.from_quat(
                            [initial_quat[wristidx],grasp_rotation.as_quat(scalar_first=True)],scalar_first=True))
                        wrist_correction=np.zeros(3)
                    active=item
                    retry_ticks=0
                    attempted_retry=False
                    attempt_offset=item_grasp_offset(item.name) if args.tabletop else grasp_offset.copy()
                    grasp_wrist=place_wrist=None
                    dispatch_pick=True
                    dispatch_place=False
                    started=True
                    return advance_until(cycle_start+850,wait_for_grasp=True)
                elif skill=='place':
                    if active is not item:
                        return False
                    dispatch_place=True
                    return advance_until(cycle_start+round(args.seconds/.02))
                elif skill=='carry':
                    if active is not item:
                        return False
                    dispatch_walk=True
                    return advance_until(cycle_start+round((17.+walk_duration)/.02))
                return False

            advance_until(60)
            if args.structured_task:
                composition=execute_transfer(
                    task_spec,json.loads(args.knowledge.read_text()),program,
                    invoke_phase,samples,visual_observations,pieces,lambda:fall,base_goal=base_goal)
            else:
                from humanoid_skill_lab.evaluation.dex3_transfer import evaluate_transfer
                order=reversed(pieces) if args.diagnostic_reverse else pieces
                for item in order:
                    for skill in ('pick','place'):
                        if not invoke_phase(skill,item):
                            break
                        outcome=evaluate_transfer({**samples[item.name],'fall':fall},item.destination)
                        if not (outcome['safe'] and 'lift' in outcome['gate_times_s']
                                if skill=='pick' else outcome['success']):
                            break
                    else:
                        continue
                    break
        else:
            for _ in simulation:
                pass
    finally:
        if renderer is not None:renderer.close()
    rows=np.array(rows);np.savetxt(out/'trajectory.csv',rows,delimiter=',',header='time,root_x,root_y,root_z,wrist_x,wrist_y,wrist_z,target_x,target_y,target_z,prop_x,prop_y,prop_z,wrist_error_m,hand_contact_parts,finger_close',comments='')
    np.savez_compressed(out/'states.npz',qpos=np.array(states),time=rows[:,0])
    if servo_rows:np.savetxt(out/'servo_corrections.csv',servo_rows,delimiter=',',header='time,root_dx,root_dy,root_dz,wrist_dx,wrist_dy,wrist_dz',comments='')
    if frames:
        import imageio.v2 as imageio
        imageio.mimwrite(out/'dex3_pick_trial.mp4',frames,fps=50,macro_block_size=1)
    report=dict(task='Dex3 pick benchmark',success=bool(navigation_success and not fall and lift_contact_frames>=50 and rows[-1,12]>.88),fall_detected=fall,
        simulated_seconds=float(d.time),max_prop_height_m=max_prop_height,final_prop_position_m=rows[-1,10:13].tolist(),hand_contact_seconds=contact_frames*.02,lifted_contact_seconds=lift_contact_frames*.02,contact_parts=sorted(contact_parts),
        mean_wrist_tracking_error_m=float(rows[:,13].mean()),final_wrist_tracking_error_m=float(rows[-1,13]),initial_robot_root_m=initial_root.tolist(),initial_benchmark_prop_m=initial_prop.tolist(),
        mean_manipulation_wrist_error_m=float(rows[rows[:,0]>=pick_start+2,13].mean()) if rows[-1,0]>=pick_start+2 else None,environment_contacts_above_1n=environment_contacts,
        scene_fingerprint=scene_fingerprint(args.scene.parent)['sha256'],benchmark_variant='Only added red test_block is reset to an accessible table edge; initial robot pose is set near it. Video-observed objects remain in place.',
        object_weld_or_external_force=False,root_teleport_during_execution=False,controller='Released 29-DoF BFM controls body; separate torque-limited Dex3 finger PD',
        task_space_servo=bool(args.pose_servo),state_access='Simulator root/wrist/object state; no visual perception policy',
        settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},limitations=['Exploratory scripted grasp, not a trained autonomous manipulation agent.','Scene dimensions and object physical properties are provisional.'])
    if args.navigate_first:report.update(agent='A* base approach -> lower -> BFM hand reach -> finger close -> lift and hold',navigation_success=navigation_success,navigation_goal_error_m=navigation_error,pick_start_seconds=float(pick_start),planned_path_m=path.tolist())
    if args.transfer:
        from humanoid_skill_lab.evaluation.dex3_transfer import evaluate_transfer
        assessments={}
        for item in pieces:
            suffix='' if item.name==pieces[0].name else '_'+item.name
            samples[item.name]['fall']=fall
            np.savez_compressed(out/f'transfer_telemetry{suffix}.npz',**samples[item.name])
            assessments[item.name]=evaluate_transfer(samples[item.name],item.destination,base_goal=base_goal)
        assessment=assessments[pieces[0].name]
        report.update(task=f'Dex3 {args.family}',success=all(result['success'] for result in assessments.values()),assessment=assessment,
                      state_access='Head RGB-D object and destination localization; simulator robot proprioception' if camera else 'Simulator state diagnostic',
                      physics='MuJoCo Warp' if args.warp_physics else 'MuJoCo CPU',
                      destination_m=destination.tolist(), visual_observations=visual_observations)
        if args.tabletop:
            from dataclasses import asdict
            from humanoid_skill_lab.provenance import digest
            perception_backend = 'local_qwen3_vl' if args.vision_snapshot else 'openai_api'
            perception_model = (args.vision_snapshot.resolve().name if args.vision_snapshot
                                else json.loads(args.llm_config.read_text()).get('model'))
            scene_label = args.scene.parent.name
            horizon = {'pick': 1, 'pick_place': 2, 'ordered_sort': 4}[args.tabletop_task]
            if args.tabletop_task == 'pick':
                distractor=samples[pieces[1].name]
                preserved=not any(distractor['hand_contact']) and np.max(np.linalg.norm(
                    np.asarray(distractor['position'])-distractor['position'][0],axis=1)) < .02
                stage=('safety' if not assessment['safe'] else 'perception' if not visual_observations else
                       'grasp' if 'grasp' not in assessment['gate_times_s'] else
                       'lift' if 'lift' not in assessment['gate_times_s'] else
                       'hold' if not assessment['pick_success'] else
                       'wrong_object' if not preserved else None)
                assessment.update(success=stage is None, first_failed_gate=stage)
                overall_success = stage is None
                task_title = f'Pick {pieces[0].name} on {scene_label}'
            elif args.tabletop_task == 'pick_place':
                distractor=samples[pieces[1].name]
                preserved=not any(distractor['hand_contact']) and np.max(np.linalg.norm(
                    np.asarray(distractor['position'])-distractor['position'][0],axis=1)) < .02
                saw_obj = any(pieces[0].block_marker in obs for obs in visual_observations)
                saw_tray = any(pieces[0].pad_marker in obs for obs in visual_observations)
                stage=('safety' if not assessment['safe'] else
                       'perception' if not (saw_obj and saw_tray) else
                       assessment['first_failed_gate'] if not assessment['success'] else
                       'wrong_object' if not preserved else None)
                assessment.update(success=stage is None, first_failed_gate=stage)
                overall_success = stage is None
                task_title = f'Pick {pieces[0].name} and place on {pieces[0].target} in {scene_label}'
            else:
                preserved = True
                failed_stages = [assessments[item.name]['first_failed_gate']
                                 for item in pieces if not assessments[item.name]['success']]
                saw_first = (any(pieces[0].block_marker in obs for obs in visual_observations)
                             and any(pieces[0].pad_marker in obs for obs in visual_observations))
                stage=('safety' if any(not assessments[item.name]['safe'] for item in pieces) else
                       'perception' if failed_stages and not saw_first else
                       (failed_stages[0] if failed_stages else None))
                overall_success = all(assessments[item.name]['success'] for item in pieces) and not fall
                task_title = f'Ordered sort {pieces[0].name} and {pieces[1].name} in {scene_label}'
            report.update(task=task_title,task_type=args.tabletop_task,horizon=horizon,scene_name=scene_label,
                          success=overall_success,first_failed_gate=stage,distractor_preserved=bool(preserved),
                          perception_backend=perception_backend,perception_model=perception_model,
                          cost=dict(wall_seconds=time.monotonic()-wall_started,simulated_seconds=float(d.time),
                                    perception_calls=perception_calls,perception_latency_seconds=perception_latency_s),
                          support_height_m=tabletop_support_height,
                          desk_collider_shift_m=None if args.workcell else tabletop.DESK_COLLIDER_SHIFT,
                          camera_frames=camera_frames,rgb_source='Registered Gaussian room, realistically shaded G1 and textured dynamic assets',
                          depth_source='Mesh',camera='head_rgbd',splat_sha256=digest(args.splats),
                          assets={name:{**asdict(tabletop.ASSETS[name]),
                                        'mesh_sha256':digest(out/f'{name}.obj'),
                                        'texture_sha256':digest(out/f'{name}.png'),
                                        'provenance':'Procedural metric object geometry and texture'} for name in names},
                          benchmark_variant='Catalog meshes on calibrated desk or screened workcell')
        if len(pieces)>1:
            report['object_assessments']=assessments
        if diagnostic_sequence:
            report['diagnostic_sequence']=True
        if cross_workcell:
            report['held_route']={'minimum_clearance_m':route_clearance,
                                  'base_goal_m':base_goal.tolist(),'length_m':float(np.linalg.norm(walk_delta))}
        if program is not None:
            from humanoid_skill_lab.skills.dex3_transfer import action_version
            report['actions']={name:action_version(program,name) for name in ('pick','place','carry') if program.get(name) is not None}
        if retry:
            report['contact_retries']=retry_events
        if args.box_size is not None:
            report['box']={'size_m':args.box_size,'mass_kg':float(m.body_mass[blockid])}
        if composition is not None:
            targets_required={item.name for item in pieces
                              if f'object_in_region({item.name},{item.target})' in task_spec['goals']}
            for goals in task_spec.get('ordered_goals',[]):
                targets_required.update(item.name for item in pieces
                                        if f'object_in_region({item.name},{item.target})' in goals)
            untouched={}
            for item in pieces:
                if item.name in targets_required:
                    continue
                telemetry=samples[item.name]
                positions=np.asarray(telemetry['position'])
                maximum_displacement=float(np.linalg.norm(positions[:,:2]-positions[0,:2],axis=1).max())
                untouched[item.name]={'max_xy_displacement_m':maximum_displacement,
                                      'contact':any(telemetry['hand_contact']),
                                      'preserved':maximum_displacement<.02 and not any(telemetry['hand_contact'])}
            report['composition']=composition
            report['required_objects']=sorted(targets_required)
            report['untouched_objects']=untouched
            report['success']=(bool(targets_required) and composition['status']=='success'
                               and all(assessments[name]['success'] for name in targets_required)
                               and all(row['preserved'] for row in untouched.values()))
    report_path=out/'metrics.json' if args.transfer else Path(f'reports/dex3_pick_{args.run_name}.json')
    report_path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
