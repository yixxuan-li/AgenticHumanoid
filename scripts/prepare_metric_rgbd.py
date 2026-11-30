"""Prepare timestamp-associated measured TUM RGB-D without an Atlas API call."""
import argparse
import json
import os
from pathlib import Path
import tarfile
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR","1")
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp


def records(path):
    return [(float(parts[0]),parts[1]) for line in path.read_text().splitlines()
            if (parts:=line.split()) and not parts[0].startswith('#')]


def prepare_trajectory(values):
    raw=len(values)
    values=values[np.isfinite(values).all(axis=1)&(np.linalg.norm(values[:,4:8],axis=1)>1e-8)]
    valid=len(values)
    _,indices=np.unique(values[:,0],return_index=True)
    values=values[indices]  # np.unique returns timestamps in increasing order.
    if len(values)<2:raise ValueError("Insufficient distinct valid mocap timestamps")
    return values,dict(raw_rows=raw,valid_rows=valid,duplicate_timestamps_removed=valid-len(values),
                       duplicate_policy="Keep first recorded pose at each timestamp; sort by timestamp")


def main():
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--count",type=int,default=96);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    extract=a.archive.parent/"extracted";extract.mkdir(exist_ok=True)
    folder=extract/a.archive.name.removesuffix('.tgz')
    if not (folder/"depth.txt").exists():
        with tarfile.open(a.archive) as archive:
            members=[m for m in archive.getmembers() if m.isfile() and Path(m.name).suffix in {'.png','.txt'}]
            archive.extractall(extract,members=members,filter='data')
    color=records(folder/"rgb.txt");depth=records(folder/"depth.txt")
    dt=np.array([r[0] for r in depth]);gt=np.loadtxt(folder/"groundtruth.txt")
    gt,trajectory_stats=prepare_trajectory(gt);slerp=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))
    # Measured mocap world is Z-up. This proper rotation converts it to the
    # Y-up native convention accepted by the existing scene exporter.
    native_from_mocap=np.array([[1.,0,0],[0,0,1.],[0,-1.,0]])
    # TUM recommends ROS default intrinsics for registered fr1/fr2 depth;
    # fr3 is already undistorted and has its published zero-distortion model.
    fx,fy,cx,cy=(535.4,539.2,320.1,247.6) if 'freiburg3' in folder.name else (525.,525.,319.5,239.5)
    assets=a.output/"pose";assets.mkdir();frames=[];selected=[];points=[];colors=[];associations=[]
    skipped=0
    for index in np.unique(np.linspace(0,len(color)-1,min(a.count,len(color)),dtype=int)):
        timestamp,rgb_name=color[index]
        nearest=int(np.argmin(abs(dt-timestamp)));gap=abs(dt[nearest]-timestamp)
        k=int(np.searchsorted(gt[:,0],timestamp))
        if gap>.02 or k==0 or k==len(gt) or gt[k,0]-gt[k-1,0]>.05:
            skipped+=1;continue
        i=len(frames);rgb=cv2.imread(str(folder/rgb_name));z=cv2.imread(str(folder/depth[nearest][1]),cv2.IMREAD_UNCHANGED).astype(np.float32)/5000.
        valid=np.isfinite(z)&(z>.3)&(z<5.)
        z[~valid]=0
        depth_file=assets/f"depth_{i:03d}.exr";confidence_file=assets/f"validity_{i:03d}.png"
        cv2.imwrite(str(depth_file),z);cv2.imwrite(str(confidence_file),valid.astype(np.uint8)*255)
        pos=np.array([np.interp(timestamp,gt[:,0],gt[:,j]) for j in [1,2,3]])
        rot=slerp(timestamp).as_matrix()
        rub=native_from_mocap@rot@np.diag([1.,-1.,-1.]);origin=native_from_mocap@pos
        camera=dict(extrinsics=dict(position=origin.tolist(),quaternion=Rotation.from_matrix(rub).as_quat().tolist(),coordinateSystem="rub"),
                    intrinsics=dict(width=640,height=480,fx=fx,fy=fy,cx=cx,cy=cy))
        frames.append(dict(imageAsset=dict(path=str((folder/rgb_name).resolve())),camera=camera,
                           depth=dict(depthAsset=dict(path=str(depth_file.resolve())),confidenceAsset=dict(path=str(confidence_file.resolve())))))
        selected.append(dict(path=str((folder/rgb_name).resolve()),time_seconds=float(timestamp-color[0][0]),source_extracted_index=int(index),timestamp=timestamp))
        associations.append(dict(color_timestamp=timestamp,depth_timestamp=float(dt[nearest]),time_error_s=float(gap),mocap_bracket_s=float(gt[k,0]-gt[k-1,0])))
        if i%4!=3:
            yy,xx=np.mgrid[0:480:6,0:640:6];zz=z[::6,::6];v=valid[::6,::6]
            xyz=np.stack([(xx-cx)*zz/fx,(yy-cy)*zz/fy,zz],axis=-1)
            world=xyz@(native_from_mocap@rot).T+origin
            points.append(world[v]);colors.append(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)[::6,::6][v])
    if len(frames)<12:raise ValueError("Insufficient associated measured RGB-D frames")
    keep=[i for i in range(len(frames)) if i%4!=3];held=[i for i in range(len(frames)) if i%4==3]
    op=dict(id="local_measured_"+folder.name,done=True,error=None,response=dict(frames=frames),
            source="Measured TUM RGB-D and timestamp-interpolated motion-capture poses, not Atlas estimated depth")
    for path in [a.output/"pose_operation.json",assets/"operation.json"]:path.write_text(json.dumps(op,indent=2)+'\n')
    (a.output/"selected_frames.json").write_text(json.dumps(selected,indent=2)+'\n')
    (a.output/"curation.json").write_text(json.dumps(dict(retained_real_indices=keep,rejected_real_indices=[],heldout_real_indices=held,retained_generated=[],
                                                        reason="Every fourth associated frame reserved for held-out geometry review; no held-out RGB/depth enters mesh fusion or floor fitting"),indent=2)+'\n')
    cloud=np.concatenate(points);np.savez_compressed(a.output/"posed_points.npz",points=cloud,colors=np.concatenate(colors))
    # Robust near-horizontal floor from measured points only.
    low=cloud[cloud[:,1]<=np.quantile(cloud[:,1],.15)];rng=np.random.default_rng(0)
    sample=low[rng.choice(len(low),min(10000,len(low)),replace=False)];best=np.zeros(len(sample),bool)
    for _ in range(600):
        abc=sample[rng.choice(len(sample),3,replace=False)];n=np.cross(abc[1]-abc[0],abc[2]-abc[0]);length=np.linalg.norm(n)
        if length<1e-8:continue
        n/=length
        if abs(n[1])<np.cos(np.deg2rad(20)):continue
        mask=np.abs((sample-abc[0])@n)<.015
        if mask.sum()>best.sum():best=mask
    if best.sum()<50:raise ValueError("Insufficient measured floor evidence")
    floor=sample[best];center=floor.mean(0);_,_,vh=np.linalg.svd(floor-center,full_matrices=False);normal=vh[-1]
    if normal[1]<0:normal=-normal
    align=Rotation.align_vectors([[0,1,0]],[normal])[0].as_matrix()
    cal=dict(scale=1.,floor_y=float((align@center)[1]),floor_rotation=align.tolist(),measured=False,
             scale_status="metric_rgbd_sensor_with_mocap_poses",anchor=dict(description="TUM pre-scaled metric depth: PNG/5000; original timestamp associations, interpolated mocap poses; no assumed furniture size",measured=False),
             floor_point_count=len(floor),floor_rms_native=float(np.sqrt(np.mean(((floor-center)@normal)**2))),
             limitations=["Metric sensor units do not certify complete geometry or physical parameters.","ROS default intrinsics are used for pre-registered fr1/fr2 depth as recommended by TUM; residual calibration error remains.","Unseen surfaces remain unknown; floor extent is inferred by the exporter."])
    (a.output/"calibration.json").write_text(json.dumps(cal,indent=2)+'\n')
    report=dict(source=folder.name,metric_depth_scale=5000,additional_sensor_ds_correction_applied=False,intrinsics=[fx,fy,cx,cy],
                frames=len(frames),fusion_frames=len(keep),heldout_frames=len(held),skipped_associations=skipped,trajectory_preprocessing=trajectory_stats,
                associations=associations,frame_convention="Mocap Z-up to native Y-up [x,z,-y]; optical camera to RUB [x,-y,-z]",
                source_reference="https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats")
    (a.output/"measured_rgbd_report.json").write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='associations'},indent=2))


if __name__=="__main__":main()
