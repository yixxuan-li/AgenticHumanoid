"""Compare real frames, native splats and the locally reconstructed mesh."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault("MUJOCO_GL","egl");os.environ.setdefault("EGL_PLATFORM","surfaceless")
import mujoco
from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser();p.add_argument("--capture",type=Path,required=True);p.add_argument("--workspace",type=Path);p.add_argument("--scene",type=Path);p.add_argument("--output",type=Path);p.add_argument("--without-splats",action="store_true");a=p.parse_args()
    scene=a.scene or a.capture/"scene";workspace=a.workspace or a.capture/"atlas";review=a.output or a.capture/"mesh_review";review.mkdir(exist_ok=True)
    selected=json.loads((workspace/"selected_frames.json").read_text())
    keep=json.loads((workspace/"curation.json").read_text())["retained_real_indices"]
    indices=[0,7] if 0 in keep and 7 in keep else [keep[0],keep[len(keep)//2]]
    model=mujoco.MjModel.from_xml_path(str(scene/"scene.xml"));data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    sheet=Image.new("RGB",(960 if a.without_splats else 1440,2*390),"#172326");draw=ImageDraw.Draw(sheet)
    with mujoco.Renderer(model,height=720,width=960) as renderer:
        for row,i in enumerate(indices):
            renderer.update_scene(data,camera=f"source_{i:03d}")
            mesh=Image.fromarray(renderer.render());mesh.save(review/f"source_{i:03d}.png")
            images=[Image.open(selected[i]["path"]).convert("RGB"),None,mesh]
            splat=a.capture/"splat_review"/f"source_{i:03d}.png"
            if splat.exists():images[1]=Image.open(splat).convert("RGB")
            labels=["REAL RGB-D FRAME","NATIVE ATLAS SPLATS","LOCAL RGB-D TSDF MESH"]
            if a.without_splats:images=[images[0],images[2]];labels=[labels[0],labels[2]]
            for col,(label,image) in enumerate(zip(labels,images)):
                draw.text((col*480+8,row*390+8),f"{label} — view {i}",fill="white")
                if image is not None:sheet.paste(image.resize((480,360)),(col*480,row*390+26))
    sheet.save(review/"source_comparison.jpg")
    if not a.without_splats:sheet.save(a.capture/"source_splat_mesh_comparison.jpg")
    mf=json.loads((scene/"manifest.json").read_text())
    for name in ["photo_cutaway_ceiling","photo_cutaway_front"]:
        body=model.body(name);start=int(body.geomadr[0]);count=int(body.geomnum[0]);model.geom_rgba[start:start+count,3]=0
    with mujoco.Renderer(model,height=720,width=960) as renderer:
        camera=mujoco.MjvCamera();camera.lookat[:]=[mf["dimensions"][0]/2,mf["dimensions"][1]/2,.6]
        camera.distance=max(mf["dimensions"][:2])*1.2;camera.azimuth=-90;camera.elevation=-55
        renderer.update_scene(data,camera=camera);Image.fromarray(renderer.render()).save(review/"overview.png")
    print("Rendered independent mesh review:",a.capture)


if __name__=="__main__":main()
