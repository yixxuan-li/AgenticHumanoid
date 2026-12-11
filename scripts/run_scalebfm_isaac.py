"""Retired ScaleBFM runner that consumed Isaac articulation state."""

import argparse
from pathlib import Path


parser=argparse.ArgumentParser()
parser.add_argument('--task',choices=['squat','navigate','explore'],default='navigate')
parser.add_argument('--plan',type=Path,help='Scene-bound A* waypoints for exploration')
parser.add_argument('--video',action='store_true')
parser.add_argument('--run-name',default='')
parser.add_argument('--robot-usd',type=Path,help='Optional converted G1/Dex3 asset for a separate body-control check')
parser.add_argument('--seconds',type=float,default=12.)
parser.add_argument('--scene',type=Path,default=Path('outputs/worldlabs_scene/scene.usda'))
parser.add_argument('--fast-exit',action='store_true')
parser.add_argument("--headless", action="store_true")
parser.add_argument("--device")
parser.parse_args()
parser.error("onboard_control_unavailable: the legacy Isaac runner consumed simulator state")
