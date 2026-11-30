"""Local TSDF visual mesh and observed-surface voxel boxes from posed RGB-D.

Offline fallback: no Atlas splats2Mesh output and no recovered object physics.
"""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR","1")
os.environ.setdefault("OMP_NUM_THREADS","2")
import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh


def bake(mesh):
    vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles);colors=np.asarray(mesh.vertex_colors)
    size=4;columns=int(np.ceil(np.sqrt(len(faces))));edge=2**int(np.ceil(np.log2(columns*size)))
    atlas=np.zeros((edge,edge,3),dtype=np.uint8)
    yy,xx=np.mgrid[:size,:size]/(size-1)
    weights=np.stack([np.maximum(0,1-xx-yy),xx,yy],axis=-1);weights/=weights.sum(-1,keepdims=True)
    for begin in range(0,len(faces),5000):
        end=min(begin+5000,len(faces))
        tiles=np.clip(np.einsum('hwk,fkc->fhwc',weights,colors[faces[begin:end]])*255,0,255).astype(np.uint8)
        for i,tile in enumerate(tiles,begin):
            x=(i%columns)*size;y=(i//columns)*size;atlas[y:y+size,x:x+size]=tile
    indices=np.arange(len(faces));x=(indices%columns)*size;y=(indices//columns)*size
    pixel=np.stack([np.column_stack([x+.5,y+.5]),np.column_stack([x+size-.5,y+.5]),np.column_stack([x+.5,y+size-.5])],axis=1)
    uv=pixel.reshape(-1,2)/edge;uv[:,1]=1-uv[:,1]
    result=trimesh.Trimesh(vertices=vertices[faces].reshape(-1,3),faces=np.arange(len(faces)*3).reshape(-1,3),process=False)
    result.visual=trimesh.visual.texture.TextureVisuals(uv=uv,image=Image.fromarray(atlas))
    return result


def merge_voxels(cells):
    remaining=set(map(tuple,cells));boxes=[]
    for start in sorted(remaining):
        if start not in remaining:continue
        x,y,z=start;end=x+1
        while (end,y,z) in remaining:end+=1
        zend=z+1
        while all((i,y,zend) in remaining for i in range(x,end)):zend+=1
        yend=y+1
        while all((i,yend,k) in remaining for i in range(x,end) for k in range(z,zend)):yend+=1
        for i in range(x,end):
            for j in range(y,yend):
                for k in range(z,zend):remaining.remove((i,j,k))
        boxes.append((np.array([x,y,z]),np.array([end,yend,zend])))
    return boxes


def main():
    p=argparse.ArgumentParser();p.add_argument("--workspace",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--source-label",default="curated Atlas posed RGB-D");p.add_argument("--voxel-m",type=float,default=.03);p.add_argument("--collider-m",type=float,default=.08);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    op=json.loads((a.workspace/"pose/operation.json").read_text())
    keep=json.loads((a.workspace/"curation.json").read_text())["retained_real_indices"]
    cal=json.loads((a.workspace/"calibration.json").read_text());scale=cal["scale"]
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=a.voxel_m/scale,sdf_trunc=3*a.voxel_m/scale,
                                                      color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    def local(asset):
        f=Path(asset["path"]);return f if f.exists() else a.workspace/"pose"/f.name
    for i in keep:
        f=op["response"]["frames"][i];k=f["camera"]["intrinsics"];e=f["camera"]["extrinsics"]
        depth=cv2.imread(str(local(f["depth"]["depthAsset"])),cv2.IMREAD_UNCHANGED)
        if depth.ndim==3:depth=depth[...,0]
        confidence=cv2.imread(str(local(f["depth"]["confidenceAsset"])),0)
        rgb=cv2.cvtColor(cv2.imread(str(local(f["imageAsset"]))),cv2.COLOR_BGR2RGB)
        rgb=cv2.resize(rgb,(depth.shape[1],depth.shape[0]))
        depth=depth.astype(np.float32);depth[(~np.isfinite(depth))|(depth<=0)|(confidence<=64)]=0
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)),
                  o3d.geometry.Image(np.ascontiguousarray(depth)),depth_scale=1.,depth_trunc=8./scale,convert_rgb_to_intensity=False)
        intrinsic=o3d.camera.PinholeCameraIntrinsic(k["width"],k["height"],k["fx"],k["fy"],k["cx"],k["cy"])
        world_from_camera=np.eye(4);world_from_camera[:3,:3]=Rotation.from_quat(e["quaternion"]).as_matrix()@np.diag([1.,-1.,-1.]);world_from_camera[:3,3]=e["position"]
        volume.integrate(rgbd,intrinsic,np.linalg.inv(world_from_camera))
        print("Integrated real posed frame",i,flush=True)
    mesh=volume.extract_triangle_mesh();mesh.remove_degenerate_triangles();mesh.remove_duplicated_triangles();mesh.remove_duplicated_vertices()
    if len(mesh.triangles)<100:raise ValueError("No useful observed surface mesh")
    if len(mesh.triangles)>120000:mesh=mesh.simplify_quadric_decimation(120000)
    mesh.compute_vertex_normals();o3d.io.write_triangle_mesh(str(a.output/"observed_mesh.ply"),mesh)
    visual=bake(mesh);visual.export(a.output/"mesh.glb")
    vertices=np.asarray(mesh.vertices);align=np.asarray(cal["floor_rotation"])
    leveled=vertices@align.T;voxel=a.collider_m/scale
    cells=np.unique(np.floor(leveled/voxel).astype(int),axis=0)
    # The exporter supplies its explicit continuous floor. Voxel boxes here
    # represent only observed elevated surfaces, not invented room completion.
    cells=cells[(cells[:,1]+1)*voxel>cal["floor_y"]+.08/scale]
    boxes=merge_voxels(cells)
    colliders=trimesh.Scene()
    for i,(lo,hi) in enumerate(boxes):
        solid=trimesh.creation.box(extents=(hi-lo)*voxel)
        transform=np.eye(4);transform[:3,:3]=align.T;transform[:3,3]=align.T@((lo+hi)/2*voxel)
        colliders.add_geometry(solid,node_name=f"observed_box_{i}",transform=transform)
    colliders.export(a.output/"colliderBoxes.glb")
    report=dict(method="Local Open3D TSDF on "+a.source_label,atlas_splats2mesh_executed=False,
                open3d_version=o3d.__version__,real_frame_indices=keep,voxel_m=a.voxel_m,collider_voxel_m=a.collider_m,
                vertices=len(mesh.vertices),triangles=len(mesh.triangles),collider_boxes=len(boxes),
                appearance="TSDF vertex colors baked into per-triangle image texture; native splats provide higher-quality visual review",
                limitations=["Only confidence-filtered observed surfaces are fused.","Voxel boxes approximate observed surfaces; unseen furniture volume is not recovered.",
                             "Scale and floor remain provisional; a continuous floor is explicitly inferred by the exporter.","No articulation, movable scene-object identity, mass or friction is inferred."])
    (a.output/"local_mesh_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
