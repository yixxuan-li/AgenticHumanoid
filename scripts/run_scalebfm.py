"""Legacy ScaleBFM entry point. The onboard navigation benchmark is test_onboard_navigation.py."""

import argparse
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['squat','navigate','explore','reach'],default='squat')
    p.add_argument('--mode',type=int,default=None);p.add_argument('--device',default='cpu')
    p.add_argument('--seconds',type=float,default=8.0);p.add_argument('--video',action='store_true');p.add_argument('--speed',type=float,default=.12)
    p.add_argument('--run-name',default='');p.add_argument('--source',type=Path,default=Path('vendor/ScaleBFM'));p.add_argument('--scene',type=Path,default=Path('outputs/worldlabs_scene/scene.xml'))
    p.parse_args()
    p.error("onboard_control_unavailable: the legacy ScaleBFM runner consumed simulator state")


if __name__ == "__main__":
    main()
