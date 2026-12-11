"""Legacy pick entry point. The physical onboard benchmark is test_onboard_stationary_pick.py."""

import argparse
from pathlib import Path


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
    p.parse_args()
    p.error("onboard_manipulation_unavailable: this runner requires privileged simulator localization")


if __name__ == "__main__":
    main()
