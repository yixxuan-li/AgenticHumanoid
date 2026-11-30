"""Held-out sensor-depth comparison at measured cameras, without pose fitting."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault("MUJOCO_GL","egl");os.environ.setdefault("EGL_PLATFORM","surfaceless")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR","1")
import cv2
import mujoco
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument("--workspace",type=Path,required=True);p.add_argument("--scene",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    frames=json.loads((a.workspace/"pose_operation.json").read_text())["response"]["frames"]
    curation=json.loads((a.workspace/"curation.json").read_text())
    held=curation["heldout_real_indices"]
    if set(held)&set(curation["retained_real_indices"]):raise ValueError("Held-out depth entered fusion")
    m=mujoco.MjModel.from_xml_path(str(a.scene/"scene.xml"));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    option=mujoco.MjvOption();option.geomgroup[:]=0;option.geomgroup[1]=1
    rows=[];errors=[]
    with mujoco.Renderer(m,height=480,width=640) as renderer:
        renderer.enable_depth_rendering()
        for i in held:
            raw=cv2.imread(frames[i]["depth"]["depthAsset"]["path"],cv2.IMREAD_UNCHANGED)
            if raw.ndim==3:raw=raw[...,0]
            valid=np.isfinite(raw)&(raw>.3)&(raw<5.)
            renderer.update_scene(d,camera=f"source_{i:03d}",scene_option=option)
            prediction=renderer.render().copy()
            rendered=np.isfinite(prediction)&(prediction>.3)&(prediction<5.)
            matched=valid&rendered
            delta=np.abs(prediction[matched]-raw[matched])
            errors.append(delta)
            rows.append(dict(index=i,measured_valid_pixels=int(valid.sum()),matched_pixels=int(matched.sum()),
                             coverage=float(matched.sum()/max(1,valid.sum())),
                             median_abs_depth_error_m=float(np.median(delta)) if len(delta) else None,
                             p90_abs_depth_error_m=float(np.quantile(delta,.9)) if len(delta) else None))
    all_errors=np.concatenate(errors) if errors else np.array([])
    report=dict(method="Direct measured-camera held-out depth comparison; no camera fitting; visual mesh only, inferred floor and collision boxes excluded",
                heldout_frames=len(held),mean_pixel_coverage=float(np.mean([r["coverage"] for r in rows])) if rows else None,
                median_abs_depth_error_m=float(np.median(all_errors)) if len(all_errors) else None,
                p90_abs_depth_error_m=float(np.quantile(all_errors,.9)) if len(all_errors) else None,rows=rows,
                heldout_depth_used_for_fusion=False,heldout_rgb_used_for_texture=False,
                limitations=["Errors are measured on matched visible pixels; missing surfaces are reported through coverage, not assigned zero error.",
                             "Depth/pose calibration and finite voxel resolution contribute error.","These measurements do not validate unseen geometry, movable objects or robot task success."])
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))


if __name__=="__main__":main()
