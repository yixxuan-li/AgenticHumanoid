"""Photorealistic textured objects, oak side tables, and Gaussian-splat floor/corridor cleanup."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation


def _make_cardboard_texture(path: Path) -> Path:
    """Generate a high-res corrugated kraft cardboard shipping-box texture with tape & shipping label."""
    rng = np.random.default_rng(42)
    w, h = 512, 512
    # Warm kraft brown base + paper fiber noise + subtle vertical corrugation
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :, 0] = 186
    base[:, :, 1] = 144
    base[:, :, 2] = 98
    x = np.linspace(0, 1, w)[None, :]
    flute = 4.0 * np.sin(2.0 * np.pi * 64.0 * x)
    grain = rng.normal(0.0, 5.5, (h, w, 1))
    speckle = (rng.random((h, w, 1)) < 0.015) * rng.uniform(-28, -10, (h, w, 1))
    arr = np.clip(base + flute[:, :, None] + grain + speckle, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Subtle edge darkening (ambient occlusion near box seams)
    for b in range(14):
        alpha = int(32 * (1.0 - b / 14.0))
        c = (max(0, 145 - alpha), max(0, 108 - alpha), max(0, 72 - alpha))
        draw.rectangle([b, b, w - 1 - b, h - 1 - b], outline=c)

    # Packing tape strip across the middle seam
    draw.rectangle([0, 232, w, 276], fill=(214, 186, 138))
    draw.line([(0, 232), (w, 232)], fill=(158, 128, 86), width=2)
    draw.line([(0, 276), (w, 276)], fill=(158, 128, 86), width=2)
    draw.line([(0, 254), (w, 254)], fill=(168, 134, 92), width=2)

    # White shipping label with barcode in upper-left quadrant
    lx0, ly0, lx1, ly1 = 44, 48, 212, 168
    draw.rectangle([lx0, ly0, lx1, ly1], fill=(246, 245, 240), outline=(90, 82, 74), width=2)
    draw.rectangle([lx0 + 10, ly0 + 10, lx1 - 10, ly0 + 26], fill=(32, 34, 38))
    # Faux text lines
    draw.rectangle([lx0 + 10, ly0 + 36, lx0 + 118, ly0 + 44], fill=(68, 70, 74))
    draw.rectangle([lx0 + 10, ly0 + 52, lx0 + 142, ly0 + 58], fill=(95, 98, 104))
    # Barcode bars
    bx = lx0 + 14
    for k in range(28):
        bw = 2 if (k * 7 + 3) % 3 == 0 else 4
        if bx + bw < lx1 - 12:
            draw.rectangle([bx, ly0 + 70, bx + bw, ly1 - 12], fill=(20, 20, 22))
        bx += bw + (2 if k % 2 == 0 else 3)

    # Handling icons ("THIS SIDE UP" arrows) in lower-right
    ix, iy = 376, 336
    draw.rectangle([ix - 12, iy - 12, ix + 84, iy + 84], outline=(55, 42, 32), width=3)
    for ax in (ix + 16, ix + 56):
        draw.polygon([(ax, iy + 4), (ax - 12, iy + 26), (ax + 12, iy + 26)], fill=(55, 42, 32))
        draw.rectangle([ax - 4, iy + 26, ax + 4, iy + 58], fill=(55, 42, 32))
    draw.rectangle([ix + 4, iy + 64, ix + 68, iy + 72], fill=(55, 42, 32))

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _make_wood_crate_texture(path: Path) -> Path:
    """Generate a realistic natural slatted-wood storage crate texture."""
    rng = np.random.default_rng(7)
    w, h = 512, 512
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    # Realistic horizontal wood-grain waves
    wave = np.sin(2.0 * np.pi * (9.0 * y + 0.25 * np.sin(2.0 * np.pi * 2.0 * x)))
    fine = np.sin(2.0 * np.pi * (42.0 * y + 0.1 * np.cos(2.0 * np.pi * 3.0 * x)))
    noise = rng.normal(0.0, 4.0, (h, w))
    grain = (10.0 * wave + 4.5 * fine + noise)[:, :, None]

    base = np.array([188.0, 138.0, 88.0], dtype=np.float32)[None, None, :]
    arr = np.clip(base + grain * np.array([1.0, 0.82, 0.58]), 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Horizontal slat grooves
    for sy in (128, 256, 384):
        draw.rectangle([0, sy - 5, w, sy + 5], fill=(82, 54, 30))
        draw.line([(0, sy - 6), (w, sy - 6)], fill=(128, 88, 52), width=2)
        draw.line([(0, sy + 6), (w, sy + 6)], fill=(210, 164, 112), width=2)

    # Vertical corner frame rails + dark rivets/screws
    rail_c = (154, 108, 66)
    draw.rectangle([0, 0, 34, h], fill=rail_c, outline=(96, 66, 38), width=2)
    draw.rectangle([w - 34, 0, w, h], fill=rail_c, outline=(96, 66, 38), width=2)
    draw.rectangle([0, 0, w, 26], fill=rail_c, outline=(96, 66, 38), width=2)
    draw.rectangle([0, h - 26, w, h], fill=rail_c, outline=(96, 66, 38), width=2)
    for rx in (17, w - 17):
        for ry in (64, 192, 320, 448):
            draw.ellipse([rx - 5, ry - 5, rx + 5, ry + 5], fill=(58, 46, 38))

    # Recessed hand-grip cutout in upper center
    draw.rounded_rectangle([186, 52, 326, 98], radius=18, fill=(64, 42, 24), outline=(112, 76, 44), width=3)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _make_oak_table_texture(path: Path) -> Path:
    """Generate a warm light-oak wood grain texture for modern side tables."""
    rng = np.random.default_rng(19)
    w, h = 512, 512
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    wave = np.sin(2.0 * np.pi * (14.0 * y + 0.18 * np.sin(2.0 * np.pi * 1.5 * x)))
    noise = rng.normal(0.0, 3.0, (h, w))
    grain = (8.0 * wave + noise)[:, :, None]
    base = np.array([196.0, 162.0, 122.0], dtype=np.float32)[None, None, :]
    arr = np.clip(base + grain * np.array([1.0, 0.88, 0.72]), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def _make_linen_mat_texture(path: Path) -> Path:
    """Generate a woven teal-slate linen placemat texture for the target drop zone."""
    rng = np.random.default_rng(31)
    w, h = 256, 256
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    weave = ((x // 3 + y // 3) % 2) * 10.0 - 5.0
    noise = rng.normal(0.0, 3.5, (h, w))
    base = np.array([42.0, 138.0, 146.0], dtype=np.float32)[None, None, :]
    arr = np.clip(base + (weave + noise)[:, :, None], 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Stitched border
    draw.rectangle([10, 10, w - 11, h - 11], outline=(218, 232, 234), width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def add_realistic_support_and_object(
    spec_xml,
    task,
    start_frame_rot: Rotation,
    end_frame_rot: Rotation,
    obj_start_world: np.ndarray,
    dest_center_world: np.ndarray,
    tex_dir: Path,
) -> None:
    """Attach photorealistic textured crates, oak-and-steel side tables, and woven drop mats.

    Physics colliders (box dimensions, mass, friction, support heights) match `wholebody_mobile.py`
    identically so verified physical rollouts are preserved 1:1.
    """
    import mujoco

    tex_dir.mkdir(parents=True, exist_ok=True)
    oak_tex_path = _make_oak_table_texture(tex_dir / "oak_table.png")
    mat_tex_path = _make_linen_mat_texture(tex_dir / "linen_mat.png")
    if task.task_kind == "ground_pick_5m":
        obj_tex_path = _make_cardboard_texture(tex_dir / "cardboard_box.png")
    else:
        obj_tex_path = _make_wood_crate_texture(tex_dir / "wood_crate.png")

    # Register textures & PBR materials
    t_obj = spec_xml.add_texture(name="tex_task_obj", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(obj_tex_path.resolve()))
    m_obj = spec_xml.add_material(name="mat_task_obj", reflectance=0.04, shininess=0.18, specular=0.12)
    m_obj.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = t_obj.name

    t_oak = spec_xml.add_texture(name="tex_oak_table", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(oak_tex_path.resolve()))
    m_oak = spec_xml.add_material(name="mat_oak_table", reflectance=0.06, shininess=0.25, specular=0.18)
    m_oak.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = t_oak.name

    t_mat = spec_xml.add_texture(name="tex_linen_mat", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(mat_tex_path.resolve()))
    m_mat = spec_xml.add_material(name="mat_linen_mat", reflectance=0.02, shininess=0.08, specular=0.06)
    m_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = t_mat.name

    m_steel = spec_xml.add_material(
        name="mat_table_steel",
        rgba=[0.14, 0.15, 0.17, 1.0],
        reflectance=0.12,
        shininess=0.45,
        specular=0.35,
    )

    def _add_oak_table(body_name: str, geom_prefix: str, center_xy: np.ndarray, height: float, rot: Rotation, hx: float, hy: float):
        b = spec_xml.worldbody.add_body(
            name=body_name,
            pos=[float(center_xy[0]), float(center_xy[1]), 0.0],
            quat=rot.as_quat(scalar_first=True).tolist(),
        )
        # Invisible physics collider matching exact original pedestal footprint (group=3)
        b.add_geom(
            name=f"{geom_prefix}_collider",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, float(height / 2.0)],
            size=[hx, hy, float(height / 2.0)],
            rgba=[0.5, 0.5, 0.5, 0.0],
            friction=[0.8, 0.005, 0.0001],
            group=3,
        )
        # Photorealistic oak tabletop slab (group=2 visual only)
        slab_h = 0.020
        b.add_geom(
            name=f"{geom_prefix}_top",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, float(height - slab_h)],
            size=[hx, hy, slab_h],
            material=m_oak.name,
            contype=0,
            conaffinity=0,
            group=2,
        )
        # Four slender matte-black steel legs + lower stretcher frame
        leg_h = (height - 2 * slab_h) / 2.0
        leg_r = 0.016
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                b.add_geom(
                    name=f"{geom_prefix}_leg_{int(sx+1)}_{int(sy+1)}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[sx * (hx - 0.032), sy * (hy - 0.032), leg_h],
                    size=[leg_r, leg_r, leg_h],
                    material=m_steel.name,
                    contype=0,
                    conaffinity=0,
                    group=2,
                )
        # Lower horizontal crossbars
        b.add_geom(
            name=f"{geom_prefix}_bar_x1",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, -(hy - 0.032), 0.14],
            size=[hx - 0.032, 0.011, 0.011],
            material=m_steel.name,
            contype=0,
            conaffinity=0,
            group=2,
        )
        b.add_geom(
            name=f"{geom_prefix}_bar_x2",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, +(hy - 0.032), 0.14],
            size=[hx - 0.032, 0.011, 0.011],
            material=m_steel.name,
            contype=0,
            conaffinity=0,
            group=2,
        )

    if task.pedestal_height > 0.01:
        _add_oak_table("start_pedestal", "start_pedestal_geom", obj_start_world, task.pedestal_height, start_frame_rot, 0.24, 0.20)

    dest_z = task.dest_pedestal_height
    if dest_z > 0.01:
        _add_oak_table("dest_pedestal", "dest_pedestal_geom", dest_center_world, dest_z, end_frame_rot, 0.28, 0.24)

    # Woven slate-teal linen landing mat (thin 4 mm)
    pad_body = spec_xml.worldbody.add_body(
        name="dest_pad",
        pos=[float(dest_center_world[0]), float(dest_center_world[1]), float(dest_z + 0.004)],
        quat=end_frame_rot.as_quat(scalar_first=True).tolist(),
    )
    pad_body.add_geom(
        name="dest_pad_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.22, 0.20, 0.004],
        material=m_mat.name,
        friction=[0.9, 0.005, 0.0001],
        group=2,
    )

    # Realistic textured movable object (identical physics collider & mass!)
    sx, sy, sz = task.object_size
    obj_body = spec_xml.worldbody.add_body(
        name="task_object",
        pos=[float(obj_start_world[0]), float(obj_start_world[1]), float(task.pedestal_height + sz / 2.0 + 0.001)],
        quat=start_frame_rot.as_quat(scalar_first=True).tolist(),
    )
    obj_body.add_freejoint(name="task_object_free")
    obj_body.add_geom(
        name="task_object_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[sx / 2.0, sy / 2.0, sz / 2.0],
        mass=task.object_mass,
        material=m_obj.name,
        friction=[1.15, 0.015, 0.001],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        solref=[0.008, 1.0],
        group=2,
    )


def clean_splats_for_humanoid(
    splats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    path_xy: np.ndarray,
    extra_clear_xy: list[np.ndarray] | None = None,
    *,
    corridor_radius_m: float = 0.44,
    floor_band_max_z: float = 0.14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prevent Gaussian splats from intersecting the humanoid's feet, legs, or torso.

    1. Flattens floor-band Gaussian ellipsoids (`-0.25 <= z <= floor_band_max_z`) so they sit flush
       at `z <= -0.006 m` with thin vertical thickness, preserving full hardwood/rug appearance while
       eliminating puffy `+10 cm` floor blobs poking through feet and ankles.
    2. Prunes stray floating reconstruction noise splats (`z in [0.14, 1.90 m]`) inside the verified
       collision-free robot walking corridor and table footprints.
    """
    pos, rot, scale, rgba = [arr.copy() for arr in splats]

    # 1. Flatten floor-band splats so floor texture stays crisp and never clips feet/ankles
    floor_mask = (pos[:, 2] >= -0.25) & (pos[:, 2] <= floor_band_max_z)
    pos[floor_mask, 2] = np.minimum(pos[floor_mask, 2], -0.008)
    # Clamp all scale axes on floor splats near robot path so tilted ellipsoids cannot poke above z=0
    scale[floor_mask] = np.minimum(scale[floor_mask], 0.022)

    # 2. Prune floating noise splats inside the cleared walking corridor (above floor, below ceiling)
    # Sample path every ~0.15 m for fast vectorized distance check
    if len(path_xy) > 2:
        idx = np.linspace(0, len(path_xy) - 1, min(len(path_xy), 45), dtype=int)
        waypoints = path_xy[idx]
    else:
        waypoints = path_xy
    if extra_clear_xy:
        waypoints = np.vstack([waypoints, np.asarray(extra_clear_xy)[:, :2]])

    body_band = (pos[:, 2] > floor_band_max_z) & (pos[:, 2] < 1.95)
    body_idx = np.where(body_band)[0]
    if len(body_idx) > 0:
        bxy = pos[body_idx, :2]
        # Compute min squared distance to any corridor waypoint
        d2 = np.min(
            (bxy[:, None, 0] - waypoints[None, :, 0]) ** 2
            + (bxy[:, None, 1] - waypoints[None, :, 1]) ** 2,
            axis=1,
        )
        # Also account for large splat radii intruding into the corridor
        max_r = np.max(scale[body_idx], axis=1)
        intruding = np.sqrt(d2) < (corridor_radius_m + np.minimum(max_r, 0.20))
        keep = np.ones(len(pos), dtype=bool)
        keep[body_idx[intruding]] = False
        pos, rot, scale, rgba = pos[keep], rot[keep], scale[keep], rgba[keep]

    return (
        np.ascontiguousarray(pos, dtype=np.float32),
        np.ascontiguousarray(rot, dtype=np.float32),
        np.ascontiguousarray(scale, dtype=np.float32),
        np.ascontiguousarray(rgba, dtype=np.float32),
    )


def hide_env_proxy_meshes(model) -> None:
    """Move any rough `env_` proxy meshes out of render groups 0/1/2 so Gaussian splats render cleanly."""
    for i in range(model.ngeom):
        gname = model.geom(i).name or ""
        bname = model.body(model.geom_bodyid[i]).name or ""
        if gname.startswith("env_") or bname.startswith("env_"):
            model.geom_group[i] = 3
