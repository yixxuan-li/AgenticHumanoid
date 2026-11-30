"""Provisional floor/scale calibration for downloaded TUM RGB video captures.

AVI frame times are not original sensor timestamps. Trajectory alignment is an
estimate, never a measured scene anchor; record residuals and synchronization.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def main():
    p=argparse.ArgumentParser();p.add_argument("--capture",type=Path,required=True);a=p.parse_args()
    out=a.capture/"atlas"
    op=json.loads((out/"pose_operation.json").read_text())
    selected=json.loads((out/"selected_frames.json").read_text())
    keep=json.loads((out/"curation.json").read_text())["retained_real_indices"]
    ground=np.loadtxt(a.capture/"groundtruth.txt")
    analysis=json.loads((a.capture/"inspection/video_analysis.json").read_text())
    duration=analysis["frame_count"]/analysis["sample_fps"]
    times=ground[0,0]+np.array([selected[i]["time_seconds"] for i in keep])/duration*(ground[-1,0]-ground[0,0])
    target=np.stack([np.interp(times,ground[:,0],ground[:,j]) for j in [1,2,3]],axis=1)
    source=np.array([op["response"]["frames"][i]["camera"]["extrinsics"]["position"] for i in keep])
    x=source-source.mean(0);y=target-target.mean(0)
    u,s,vh=np.linalg.svd(y.T@x)
    signs=np.diag([1,1,np.linalg.det(u@vh)])
    rotation=u@signs@vh
    fitted_scale=float(np.sum(s*np.diag(signs))/np.sum(x*x))
    residual=np.linalg.norm(fitted_scale*x@rotation.T-y,axis=1)
    accepted=bool(.5<=fitted_scale<=2. and np.sqrt(np.mean(residual**2))<=.20)
    scale=fitted_scale if accepted else 1.
    points=np.load(out/"posed_points.npz")["points"]
    low=points[points[:,1]<=np.quantile(points[:,1],.15)]
    rng=np.random.default_rng(0)
    sample=low[rng.choice(len(low),min(6000,len(low)),replace=False)]
    best=np.zeros(len(sample),dtype=bool)
    for _ in range(500):
        abc=sample[rng.choice(len(sample),3,replace=False)]
        normal=np.cross(abc[1]-abc[0],abc[2]-abc[0]);norm=np.linalg.norm(normal)
        if norm<1e-8:continue
        normal/=norm
        if abs(normal[1])<np.cos(np.deg2rad(20)):continue
        mask=np.abs((sample-abc[0])@normal)<.012
        if mask.sum()>best.sum():best=mask
    if best.sum()<30:raise ValueError("Insufficient floor evidence for provisional plane")
    floor=sample[best];center=floor.mean(0);_,_,vh=np.linalg.svd(floor-center,full_matrices=False)
    normal=vh[-1]
    if normal[1]<0:normal=-normal
    align=Rotation.align_vectors([[0,1,0]],[normal])[0].as_matrix()
    floor_y=float((align@center)[1])
    report=dict(scale=scale,floor_y=floor_y,floor_rotation=align.tolist(),measured=False,
                scale_status="provisional_trajectory_estimate" if accepted else "provisional_native_unit_assumption",
                anchor=dict(description="Similarity fit to published metric TUM camera trajectory with approximate normalized AVI timing; no measured scene anchor",measured=False),
                trajectory_fit=dict(fitted_scale=fitted_scale,accepted=accepted,rms_m=float(np.sqrt(np.mean(residual**2))),
                                    residuals_m=residual.tolist(),video_duration_estimate_s=duration,
                                    synchronization="Linear normalized AVI duration mapped to published trajectory interval; dropped frames may bias scale"),
                floor_point_count=len(floor),floor_rms_native=float(np.sqrt(np.mean(((floor-center)@normal)**2))),
                limitations=["Floor selected by lower-tail near-horizontal RANSAC; requires visual/physics review.",
                             "No measured scene anchor; estimated scale does not certify metric geometry.",
                             "Only the observed zone is reconstructed; unseen floor extents are inferred."])
    destination=out/"calibration.json"
    if destination.exists():raise FileExistsError("Preserve existing calibration")
    destination.write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(out/"calibration_floor.npz",points=floor)
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
