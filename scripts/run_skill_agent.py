"""Retired map-based skill router."""

import argparse
from pathlib import Path


p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,default=Path('outputs/worldlabs_scene'));p.add_argument('--task',choices=['navigate','pick'],required=True);p.add_argument('--target',default='test_block');p.add_argument('--run-name',default='agent');p.add_argument('--device',default='cpu');p.add_argument('--video',action='store_true');p.add_argument('--dry-run',action='store_true')
p.parse_args()
p.error("onboard_navigation_unavailable: the skill router requires privileged scene state")
