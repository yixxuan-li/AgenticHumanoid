"""Realistic movable assets and calibrated support for the captured office."""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_skill_lab.provenance import ROOT

SCENE = ROOT / "outputs/worldlabs_scene/scene.xml"
SPLATS = ROOT / "outputs/worldlabs_viewer/room.spz"
HEIGHT = .74
DESK_COLLIDER_SHIFT = {"0099": .025, "0698": .066, "0730": .084}
CENTER = np.array([3.64320484, 3.26052820])
HALF_SIZE = np.array([.83742946, 1.67446387]) / 2
FRAME = Rotation.from_euler("z", -.02480121)


@dataclass(frozen=True)
class Asset:
    dimensions: tuple
    mass: float
    color: tuple
    profile: str
    forward_offset: float
    align_to_major_axis: bool = False
    friction: tuple = (.75, .005, .0001)


ASSETS = {
    "apple": Asset((.078, .075, .074), .145, (.76, .15, .065), "lobed fruit with stem", .09),
    "banana": Asset((.174, .082, .038), .115, (.88, .69, .12), "curved tapered fruit", .14, True),
}
SURFACES = {"desk": "office_desk", "table": "office_desk", "office desk": "office_desk"}


def resolve_pick(instruction):
    phrase = " ".join(re.findall(r"[a-z0-9]+", instruction.lower()))
    if not phrase.startswith("pick "):
        return None
    match = re.fullmatch(r"pick (?:the )?(.+?) from (?:the )?(.+)", phrase)
    if not match or match[1] not in ASSETS or match[2] not in SURFACES:
        raise ValueError("Expected pick <catalog object> from <registered surface>")
    return match[1], SURFACES[match[2]]


def layout(seed):
    rng = np.random.default_rng(seed)
    local = np.array([HALF_SIZE[0] - .11, -.47 + rng.uniform(-.04, .04), 0.])
    target = np.r_[CENTER, HEIGHT] + FRAME.apply(local)
    distractor = target + FRAME.apply([0, .24, 0])
    robot = target + FRAME.apply([.47, -.11, 0])
    robot[2] = .76
    return robot, target, distractor


def vertices(name):
    """Generate a textured ring surface in metric object coordinates."""
    longitudinal, azimuth = np.meshgrid(
        np.linspace(.001, np.pi - .001, 25), np.arange(40) * 2 * np.pi / 40, indexing="ij")
    if ASSETS[name].profile.startswith("lobed"):
        radius = np.sin(longitudinal) * (1 + .13 * np.cos(longitudinal))
        radius *= 1 + .052 * np.cos(5 * azimuth) * np.abs(np.cos(longitudinal))
        points = np.stack([radius * np.cos(azimuth), radius * np.sin(azimuth),
                           np.cos(longitudinal) - .18 * np.cos(longitudinal)**9], axis=-1)
    elif ASSETS[name].profile.startswith("curved"):
        bend = 1.2 * np.cos(longitudinal)
        radius = np.sin(longitudinal)**.64 * (1 + .075 * np.cos(5 * azimuth))
        points = np.stack([(2.65 + .54 * radius * np.cos(azimuth)) * np.sin(bend),
                           (2.65 + .54 * radius * np.cos(azimuth)) * np.cos(bend),
                           -radius * np.sin(azimuth)], axis=-1)
    else:
        raise ValueError(f"No procedural surface generator for {name}")
    flat = points.reshape(-1, 3)
    low, high = flat.min(0), flat.max(0)
    return (flat - (low + high) / 2) * np.asarray(ASSETS[name].dimensions) / (high - low)


def add_asset(spec, name, position, directory, hidden=False):
    import mujoco
    from PIL import Image

    asset = ASSETS[name]
    points = vertices(name)
    mesh_path = directory / f"{name}.obj"
    texture_path = directory / f"{name}.png"
    rows, cols = 25, 40
    curved = asset.profile.startswith("curved")
    with mesh_path.open("w") as stream:
        for point in points:
            stream.write("v %.7f %.7f %.7f\n" % tuple(point))
        for row in range(rows):
            for col in range(cols + 1):
                stream.write(f"vt {col / cols:.7f} {row / (rows - 1):.7f}\n")
        for row in range(rows - 1):
            for col in range(cols):
                corners = [(row, col), (row+1, col), (row+1, col+1), (row, col+1)]
                if curved:
                    corners.reverse()
                indices = [f"{r*cols+c%cols+1}/{r*(cols+1)+c+1}" for r, c in corners]
                stream.write(f"f {indices[0]} {indices[1]} {indices[2]}\n")
                stream.write(f"f {indices[0]} {indices[2]} {indices[3]}\n")
        for row, reverse in ((0, False), (rows-1, True)):
            for col in range(1, cols-1):
                triangle = [0, col, col+1]
                if reverse != curved:
                    triangle.reverse()
                stream.write("f " + " ".join(f"{row*cols+c+1}/{row*(cols+1)+c+1}" for c in triangle) + "\n")
    rng = np.random.default_rng(51)
    y, x = np.mgrid[0:128, 0:256]
    variation = 1 + .12*np.sin(x * np.pi/32) + .07*np.cos(y * np.pi/64)
    variation += rng.normal(0, .04, x.shape)
    variation[rng.random(x.shape) < .018] *= .52
    if curved:
        variation[(y < 8) | (y > 119)] *= .52
    Image.fromarray(np.uint8(255*np.clip(variation[..., None]*asset.color, 0, 1))).save(texture_path)
    mesh = spec.add_mesh(name=f"{name}_mesh", file=str(mesh_path.resolve()))
    texture = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D,
                               file=str(texture_path.resolve()))
    material = spec.add_material(name=name, emission=.8)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
    body = spec.worldbody.add_body(name=f"env_pick_{name}",
                                    pos=position + [0, 0, asset.dimensions[2]/2+.003],
                                    quat=FRAME.as_quat(scalar_first=True))
    body.add_freejoint(name=f"env_pick_{name}_free")
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, name=f"{name}_surface",
                  meshname=mesh.name, material=material.name, group=4 if hidden else 2,
                  contype=0, conaffinity=0, mass=0)
    # Separate convex mesh collision from RGB-D. Split the banana along its
    # length so the collision hull follows its curve.
    hull_count = 3 if curved else 1
    for index, part in enumerate(np.array_split(points, hull_count)):
        hull = spec.add_mesh(name=f"{name}_hull_{index}", uservert=part.ravel())
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=hull.name,
                      group=3, mass=asset.mass / hull_count,
                      friction=asset.friction)
    if asset.profile.startswith("lobed"):
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=(.002, 0, .036),
                      size=(.0024, .006), rgba=(.24,.12,.04,1), group=4 if hidden else 2,
                      contype=0, conaffinity=0, mass=0)
    return body


def configure(spec, props, directory, hidden=None):
    import mujoco

    for geom in list(spec.geoms):
        if geom.name.startswith("env_atlas_") and geom.group == 1:
            geom.group = 5
    for collider, shift in DESK_COLLIDER_SHIFT.items():
        body = spec.body(f"env_atlas_collider_{collider}")
        body.pos[2] -= shift
    legacy = spec.body("env_test_block")
    if legacy is not None:
        spec.delete(legacy)
    support = spec.worldbody.add_geom(
        name="env_calibrated_desk_top", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[*CENTER, HEIGHT-.018], size=[*HALF_SIZE, .018],
        quat=FRAME.as_quat(scalar_first=True), group=3, rgba=[0, 0, 0, 0])
    for name, position in props:
        add_asset(spec, name, position, directory, name == hidden)
    return support


def settle(model, data, pieces, root_address, robot_joints):
    import mujoco

    hold = np.r_[np.arange(root_address, root_address+7), robot_joints]
    robot = data.qpos[hold].copy()
    props = [model.body(piece.body).id for piece in pieces]
    velocities = np.concatenate([np.arange(model.body(body).dofadr[0],
                                            model.body(body).dofadr[0]+6) for body in props])
    fixed_velocity = np.setdiff1d(np.arange(model.nv), velocities)
    robot_geoms = [i for i in range(model.ngeom)
                   if model.geom_bodyid[i] and not model.body(model.geom_bodyid[i]).name.startswith("env_")]
    contype = model.geom_contype[robot_geoms].copy()
    conaffinity = model.geom_conaffinity[robot_geoms].copy()
    model.geom_contype[robot_geoms] = model.geom_conaffinity[robot_geoms] = 0
    try:
        for _ in range(100):
            mujoco.mj_step(model, data)
            data.qpos[hold] = robot
            data.qvel[fixed_velocity] = 0
    finally:
        model.geom_contype[robot_geoms] = contype
        model.geom_conaffinity[robot_geoms] = conaffinity
    mujoco.mj_forward(model, data)
    support = model.geom("env_calibrated_desk_top").id
    for piece in pieces:
        body = model.body(piece.body).id
        center = data.xpos[body]
        local = FRAME.inv().apply(center - np.r_[CENTER, HEIGHT])
        radius = np.linalg.norm(ASSETS[piece.name].dimensions[:2]) / 2
        contact = any(support in c.geom and body in model.geom_bodyid[c.geom]
                      for c in data.contact)
        if (not contact or np.any(np.abs(local[:2])+radius > HALF_SIZE)
                or np.linalg.norm(center[:2]-piece.source[:2]) > .025):
            raise ValueError(f"Placement blocked for {piece.name} at {center.tolist()}")
    for contact in data.contact:
        if contact.dist < -.010 and any(geom in robot_geoms for geom in contact.geom):
            names = [model.geom(int(geom)).name for geom in contact.geom]
            if any(name.startswith("env_") and not name.startswith("env_floor") for name in names):
                raise ValueError(f"Robot start intersects scene geometry {names}")
    data.time = 0.
    data.qvel[:] = 0.
    mujoco.mj_forward(model, data)
