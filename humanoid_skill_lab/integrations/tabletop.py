"""Realistic movable assets, placement trays, and multi-scene tabletop support."""
from dataclasses import dataclass
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_skill_lab.provenance import ROOT

SCENE = ROOT / "outputs/worldlabs_scene/scene.xml"
SPLATS = ROOT / "outputs/worldlabs_viewer/room.spz"
HEIGHT = 0.74
WORKCELL_TABLE_HEIGHT = 0.69
DESK_COLLIDER_SHIFT = {"0099": 0.025, "0698": 0.066, "0730": 0.084}
CENTER = np.array([3.64320484, 3.26052820])
HALF_SIZE = np.array([0.83742946, 1.67446387]) / 2
FRAME = Rotation.from_euler("z", -0.02480121)


@dataclass(frozen=True)
class Asset:
    dimensions: tuple
    mass: float
    color: tuple
    profile: str
    forward_offset: float
    height_offset: float = 0.06
    align_to_major_axis: bool = False
    friction: tuple = (0.75, 0.005, 0.0001)
    label: str = ""


ASSETS = {
    "apple": Asset((0.078, 0.075, 0.074), 0.145, (0.76, 0.15, 0.065), "lobed fruit with stem", 0.09, 0.06, label="red apple"),
    "banana": Asset((0.174, 0.082, 0.038), 0.115, (0.88, 0.69, 0.12), "curved tapered fruit", 0.14, 0.06, True, label="yellow banana"),
    "orange": Asset((0.074, 0.074, 0.072), 0.150, (0.94, 0.45, 0.06), "spherical citrus fruit", 0.105, 0.06, label="orange fruit"),
    "can": Asset((0.060, 0.060, 0.092), 0.140, (0.12, 0.44, 0.88), "cylindrical beverage can", 0.115, 0.065, label="blue cylindrical can"),
    "carton": Asset((0.066, 0.050, 0.044), 0.120, (0.16, 0.68, 0.28), "rectangular tea carton", 0.115, 0.065, label="green rectangular box"),
}

TRAYS = {
    "tray": {"label": "cyan tray", "color": (0.08, 0.78, 0.82), "size": (0.072, 0.072, 0.004)},
    "tray2": {"label": "purple tray", "color": (0.74, 0.20, 0.72), "size": (0.072, 0.072, 0.004)},
}

SURFACES = {
    "desk": "office_desk",
    "table": "office_desk",
    "office desk": "office_desk",
    "worktable": "workcell_table",
}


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
    local = np.array([HALF_SIZE[0] - 0.11, -0.47 + rng.uniform(-0.04, 0.04), 0.0])
    target = np.r_[CENTER, HEIGHT] + FRAME.apply(local)
    distractor = target + FRAME.apply([0, 0.24, 0])
    robot = target + FRAME.apply([0.47, -0.11, 0])
    robot[2] = 0.76
    return robot, target, distractor


def task_layout(
    seed,
    task_type="pick",
    *,
    workcell_placement=None,
    start_offset_se2=(0.0, 0.0, 0.0),
    object_offset_xy=(0.0, 0.0),
):
    """Return robot pose, yaw, table rotation, support height, and object/tray placements."""
    rng = np.random.default_rng(seed)
    sdx, sdy, sdyaw = (float(start_offset_se2[0]), float(start_offset_se2[1]), float(start_offset_se2[2]))
    odx, ody = (float(object_offset_xy[0]), float(object_offset_xy[1]))
    if workcell_placement is not None:
        origin = np.array([workcell_placement["position"][0], workcell_placement["position"][1], 0.0])
        yaw = float(workcell_placement["yaw"])
        table_rotation = Rotation.from_euler("z", yaw - math.pi / 2)
        support_height = WORKCELL_TABLE_HEIGHT
        robot = origin + table_rotation.apply([sdx, sdy, 0.76])
        robot_yaw = yaw + sdyaw

        def at(x, y, z=support_height):
            return origin + table_rotation.apply([x, y, z])

        dx = float(rng.uniform(-0.025, 0.025))
        dy = float(rng.uniform(-0.020, 0.020))
        if task_type == "pick":
            return {
                "robot": robot,
                "yaw": robot_yaw,
                "table_rotation": table_rotation,
                "support_height": support_height,
                "workcell_origin": origin,
                "objects": [at(0.11 + dx + odx, 0.48 + dy + ody), at(-0.11 + dx, 0.56 + dy)],
                "trays": [],
            }
        if task_type == "pick_place":
            return {
                "robot": robot,
                "yaw": robot_yaw,
                "table_rotation": table_rotation,
                "support_height": support_height,
                "workcell_origin": origin,
                "objects": [at(0.11 + dx + odx, 0.48 + dy + ody), at(0.11 + dx, 0.68 + dy)],
                "trays": [("tray", at(-0.08 + dx * 0.5, 0.48 + dy, support_height + 0.008))],
            }
        if task_type == "ordered_sort":
            return {
                "robot": robot,
                "yaw": robot_yaw,
                "table_rotation": table_rotation,
                "support_height": support_height,
                "workcell_origin": origin,
                "objects": [at(0.11 + dx * 0.6 + odx, 0.48 + dy * 0.6 + ody), at(0.11 + dx * 0.6, 0.635 + dy * 0.6)],
                "trays": [
                    ("tray", at(-0.08 + dx * 0.4, 0.48 + dy * 0.4, support_height + 0.008)),
                    ("tray2", at(-0.08 + dx * 0.4, 0.635 + dy * 0.4, support_height + 0.008)),
                ],
            }
        raise ValueError(f"Unsupported tabletop task type: {task_type}")

    # Captured office desk (`outputs/worldlabs_scene`)
    robot, target, distractor = layout(seed)
    yaw = FRAME.as_euler("xyz")[2] + math.pi
    table_rotation = Rotation.from_euler("z", yaw - math.pi / 2)
    origin = np.r_[robot[:2], 0.0]
    robot = robot + table_rotation.apply([sdx, sdy, 0.0])
    robot_yaw = yaw + sdyaw
    shifted_target = target + table_rotation.apply([odx, ody, 0.0])
    if task_type == "pick":
        return {
            "robot": robot,
            "yaw": robot_yaw,
            "table_rotation": table_rotation,
            "support_height": HEIGHT,
            "workcell_origin": origin,
            "objects": [shifted_target, distractor],
            "trays": [],
        }
    if task_type == "pick_place":
        # Note: table_rotation maps local (+x, +y) to robot-left / robot-forward on the office desk.
        tray_pos = target + table_rotation.apply([-0.19, 0.0, 0.008])
        # Keep protected distractor on the clean calibrated front edge strip, well clear of the target & tray.
        safe_distractor = target + table_rotation.apply([0.21, 0.02, 0.0])
        return {
            "robot": robot,
            "yaw": robot_yaw,
            "table_rotation": table_rotation,
            "support_height": HEIGHT,
            "workcell_origin": origin,
            "objects": [shifted_target, safe_distractor],
            "trays": [("tray", tray_pos)],
        }
    if task_type == "ordered_sort":
        obj2 = target + table_rotation.apply([0.0, 0.155, 0.0])
        tray1 = target + table_rotation.apply([-0.19, 0.0, 0.008])
        tray2 = obj2 + table_rotation.apply([-0.19, 0.0, 0.008])
        return {
            "robot": robot,
            "yaw": robot_yaw,
            "table_rotation": table_rotation,
            "support_height": HEIGHT,
            "workcell_origin": origin,
            "objects": [shifted_target, obj2],
            "trays": [("tray", tray1), ("tray2", tray2)],
        }
    raise ValueError(f"Unsupported tabletop task type: {task_type}")


def vertices(name):
    """Generate a textured surface mesh in metric object coordinates."""
    profile = ASSETS[name].profile
    longitudinal, azimuth = np.meshgrid(
        np.linspace(0.001, np.pi - 0.001, 25), np.arange(40) * 2 * np.pi / 40, indexing="ij"
    )
    if profile.startswith("lobed"):
        radius = np.sin(longitudinal) * (1 + 0.13 * np.cos(longitudinal))
        radius *= 1 + 0.052 * np.cos(5 * azimuth) * np.abs(np.cos(longitudinal))
        points = np.stack(
            [
                radius * np.cos(azimuth),
                radius * np.sin(azimuth),
                np.cos(longitudinal) - 0.18 * np.cos(longitudinal) ** 9,
            ],
            axis=-1,
        )
    elif profile.startswith("curved"):
        bend = 1.2 * np.cos(longitudinal)
        radius = np.sin(longitudinal) ** 0.64 * (1 + 0.075 * np.cos(5 * azimuth))
        points = np.stack(
            [
                (2.65 + 0.54 * radius * np.cos(azimuth)) * np.sin(bend),
                (2.65 + 0.54 * radius * np.cos(azimuth)) * np.cos(bend),
                -radius * np.sin(azimuth),
            ],
            axis=-1,
        )
    elif profile.startswith("spherical"):
        radius = np.sin(longitudinal) * (1 + 0.018 * np.cos(9 * azimuth) * np.sin(longitudinal))
        points = np.stack(
            [radius * np.cos(azimuth), radius * np.sin(azimuth), np.cos(longitudinal)],
            axis=-1,
        )
    elif profile.startswith("cylindrical"):
        # Smoothly tapered top/bottom rim of a beverage can.
        z = np.cos(longitudinal)
        taper = np.where(np.abs(z) > 0.86, 0.88 + 0.12 * (1 - (np.abs(z) - 0.86) / 0.14), 1.0)
        points = np.stack(
            [taper * np.cos(azimuth), taper * np.sin(azimuth), z],
            axis=-1,
        )
    elif profile.startswith("rectangular"):
        # Superellipsoid box with crisp beveled edges for a carton.
        cos_a = np.cos(azimuth)
        sin_a = np.sin(azimuth)
        r_xy = (np.abs(cos_a) ** 8 + np.abs(sin_a) ** 8) ** (-1 / 8)
        z = np.cos(longitudinal)
        cap = np.where(np.abs(z) > 0.90, 0.94, 1.0)
        points = np.stack(
            [cap * r_xy * cos_a, cap * r_xy * sin_a, np.sign(z) * (np.abs(z) ** 0.35)],
            axis=-1,
        )
    else:
        raise ValueError(f"No procedural surface generator for {name}")
    flat = points.reshape(-1, 3)
    low, high = flat.min(0), flat.max(0)
    return (flat - (low + high) / 2) * np.asarray(ASSETS[name].dimensions) / (high - low)


def add_asset(spec, name, position, directory, hidden=False, *, orientation=None):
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
                corners = [(row, col), (row + 1, col), (row + 1, col + 1), (row, col + 1)]
                if curved:
                    corners.reverse()
                indices = [f"{r*cols+c%cols+1}/{r*(cols+1)+c+1}" for r, c in corners]
                stream.write(f"f {indices[0]} {indices[1]} {indices[2]}\n")
                stream.write(f"f {indices[0]} {indices[2]} {indices[3]}\n")
        for row, reverse in ((0, False), (rows - 1, True)):
            for col in range(1, cols - 1):
                triangle = [0, col, col + 1]
                if reverse != curved:
                    triangle.reverse()
                stream.write("f " + " ".join(f"{row*cols+c+1}/{row*(cols+1)+c+1}" for c in triangle) + "\n")
    rng = np.random.default_rng(51 + sum(ord(ch) for ch in name))
    y, x = np.mgrid[0:128, 0:256]
    variation = 1 + 0.10 * np.sin(x * np.pi / 32) + 0.06 * np.cos(y * np.pi / 64)
    variation += rng.normal(0, 0.035, x.shape)
    if asset.profile.startswith("spherical"):
        variation[rng.random(x.shape) < 0.05] *= 0.86
    elif asset.profile.startswith("cylindrical"):
        variation[(y < 14) | (y > 114)] *= 0.72
        variation[(y >= 46) & (y <= 82)] *= 1.12
    elif asset.profile.startswith("rectangular"):
        variation[(y >= 44) & (y <= 84)] *= 1.08
    else:
        variation[rng.random(x.shape) < 0.018] *= 0.52
    if curved:
        variation[(y < 8) | (y > 119)] *= 0.52
    Image.fromarray(np.uint8(255 * np.clip(variation[..., None] * asset.color, 0, 1))).save(texture_path)
    mesh = spec.add_mesh(name=f"{name}_mesh", file=str(mesh_path.resolve()))
    texture = spec.add_texture(
        name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(texture_path.resolve())
    )
    is_metallic = asset.profile.startswith("cylindrical")
    material = spec.add_material(
        name=name,
        emission=0.06,
        specular=0.55 if is_metallic else (0.34 if not curved else 0.20),
        shininess=0.60 if is_metallic else (0.42 if not curved else 0.22),
    )
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
    quat = (orientation or FRAME).as_quat(scalar_first=True)
    body = spec.worldbody.add_body(
        name=f"env_pick_{name}",
        pos=position + [0, 0, asset.dimensions[2] / 2 + 0.003],
        quat=quat,
    )
    body.add_freejoint(name=f"env_pick_{name}_free")
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH,
        name=f"{name}_surface",
        meshname=mesh.name,
        material=material.name,
        group=4 if hidden else 2,
        contype=0,
        conaffinity=0,
        mass=0,
    )
    # Separate convex mesh collision from RGB-D. Split curved objects along their length.
    hull_count = 3 if curved else 1
    for index, part in enumerate(np.array_split(points, hull_count)):
        hull = spec.add_mesh(name=f"{name}_hull_{index}", uservert=part.ravel())
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=hull.name,
            group=3,
            mass=asset.mass / hull_count,
            friction=asset.friction,
        )
    if asset.profile.startswith("lobed"):
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            pos=(0.002, 0, 0.036),
            size=(0.0024, 0.006),
            rgba=(0.24, 0.12, 0.04, 1),
            group=4 if hidden else 2,
            contype=0,
            conaffinity=0,
            mass=0,
        )
    return body


def add_tray(spec, name, position, orientation, *, hidden=False):
    import mujoco

    tray = TRAYS[name]
    color = tray["color"]
    size = tray["size"]
    mat = spec.add_material(
        name=f"tabletop_{name}_material",
        rgba=(*color, 1.0),
        emission=0.08,
        specular=0.28,
        shininess=0.35,
    )
    rim_mat = spec.add_material(
        name=f"tabletop_{name}_rim_material",
        rgba=(color[0] * 0.72, color[1] * 0.72, color[2] * 0.72, 1.0),
        emission=0.05,
        specular=0.30,
        shininess=0.38,
    )
    quat = orientation.as_quat(scalar_first=True)
    base = spec.worldbody.add_geom(
        name=f"env_tabletop_{name}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[position[0], position[1], position[2] - size[2]],
        size=size,
        quat=quat,
        material=mat.name,
        rgba=(0.5, 0.5, 0.5, 1.0),
        group=4 if hidden else 2,
        friction=(0.95, 0.02, 0.002),
    )
    # Add low 12 mm ceramic tray rims on all four edges so spherical fruit stays stably contained.
    rim_t = 0.005
    rim_h = 0.006
    sx, sy, _ = size
    for idx, (offset, rsize) in enumerate((
        ((-sx + rim_t, 0.0, rim_h), (rim_t, sy, rim_h)),
        ((sx - rim_t, 0.0, rim_h), (rim_t, sy, rim_h)),
        ((0.0, -sy + rim_t, rim_h), (sx, rim_t, rim_h)),
        ((0.0, sy - rim_t, rim_h), (sx, rim_t, rim_h)),
    )):
        spec.worldbody.add_geom(
            name=f"env_tabletop_{name}_rim_{idx}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=np.asarray(position) + orientation.apply(offset),
            size=rsize,
            quat=quat,
            material=rim_mat.name,
            rgba=(0.5, 0.5, 0.5, 1.0),
            group=4 if hidden else 2,
            friction=(0.90, 0.02, 0.002),
        )
    return base


def configure(
    spec,
    props,
    directory,
    hidden=None,
    *,
    trays=(),
    hidden_tray=None,
    workcell_origin=None,
    table_rotation=None,
):
    import mujoco

    for geom in list(spec.geoms):
        if geom.name.startswith("env_atlas_") and geom.group == 1:
            geom.group = 5
    legacy = spec.body("env_test_block")
    if legacy is not None:
        spec.delete(legacy)

    if workcell_origin is not None and table_rotation is not None:
        table_mat = spec.add_material(
            name="tabletop_worktable_material",
            rgba=(0.28, 0.27, 0.26, 1.0),
            emission=0.02,
            specular=0.22,
            shininess=0.28,
        )
        center = workcell_origin + table_rotation.apply([0.0, 0.67, WORKCELL_TABLE_HEIGHT / 2])
        support = spec.worldbody.add_geom(
            name="env_calibrated_desk_top",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=center,
            size=(0.35, 0.31, WORKCELL_TABLE_HEIGHT / 2),
            quat=table_rotation.as_quat(scalar_first=True),
            material=table_mat.name,
            rgba=(0.5, 0.5, 0.5, 1.0),
            group=2,
            friction=(0.85, 0.005, 0.0001),
        )
        orient = table_rotation
    else:
        for collider, shift in DESK_COLLIDER_SHIFT.items():
            body = spec.body(f"env_atlas_collider_{collider}")
            if body is not None:
                body.pos[2] -= shift
        support = spec.worldbody.add_geom(
            name="env_calibrated_desk_top",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[*CENTER, HEIGHT - 0.018],
            size=[*HALF_SIZE, 0.018],
            quat=FRAME.as_quat(scalar_first=True),
            group=3,
            rgba=[0, 0, 0, 0],
        )
        orient = FRAME

    for tray_name, tray_pos in trays:
        add_tray(spec, tray_name, tray_pos, orient, hidden=(tray_name == hidden_tray))
    for name, position in props:
        add_asset(spec, name, position, directory, name == hidden, orientation=orient)
    return support


def settle(
    model,
    data,
    pieces,
    root_address,
    robot_joints,
    *,
    workcell_origin=None,
    table_rotation=None,
):
    import mujoco

    hold = np.r_[np.arange(root_address, root_address + 7), robot_joints]
    robot = data.qpos[hold].copy()
    props = [model.body(piece.body).id for piece in pieces]
    velocities = np.concatenate(
        [np.arange(model.body(body).dofadr[0], model.body(body).dofadr[0] + 6) for body in props]
    )
    fixed_velocity = np.setdiff1d(np.arange(model.nv), velocities)
    robot_geoms = [
        i
        for i in range(model.ngeom)
        if model.geom_bodyid[i] and not model.body(model.geom_bodyid[i]).name.startswith("env_")
    ]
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
        if workcell_origin is not None and table_rotation is not None:
            local = table_rotation.inv().apply(center - workcell_origin)
            half = np.array([0.35, 0.31])
            bounds_center = np.array([0.0, 0.67])
            in_bounds = bool(
                np.all(
                    np.abs(local[:2] - bounds_center) + np.linalg.norm(ASSETS[piece.name].dimensions[:2]) / 2
                    <= half
                )
            )
        else:
            local = FRAME.inv().apply(center - np.r_[CENTER, HEIGHT])
            radius = np.linalg.norm(ASSETS[piece.name].dimensions[:2]) / 2
            in_bounds = bool(np.all(np.abs(local[:2]) + radius <= HALF_SIZE))
        contact = any(support in c.geom and body in model.geom_bodyid[c.geom] for c in data.contact)
        if not contact or not in_bounds or np.linalg.norm(center[:2] - piece.source[:2]) > 0.025:
            raise ValueError(f"Placement blocked for {piece.name} at {center.tolist()}")
    for contact in data.contact:
        if contact.dist < -0.010 and any(geom in robot_geoms for geom in contact.geom):
            names = [model.geom(int(geom)).name for geom in contact.geom]
            if any(name.startswith("env_") and not name.startswith("env_floor") for name in names):
                raise ValueError(f"Robot start intersects scene geometry {names}")
    data.time = 0.0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
