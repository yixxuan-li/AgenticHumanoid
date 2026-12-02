"""Authored tabletop fixtures and typed workpieces inside registered scenes."""
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class Workpiece:
    name: str
    target: str
    body: str
    joint: str
    block_geom: str
    pad_geom: str
    source: np.ndarray
    destination: np.ndarray
    block_marker: str
    pad_marker: str


MARKER_RGBA = {
    "block": (1, 0, 0, 1),
    "destination": (0, 1, 1, 1),
    "blue_block": (0, .05, 1, 1),
    "yellow_destination": (1, .84, .04, 1),
}
WORKCELL_SEPARATION_M = .80


def workpieces(origin, rotation, source_offset, destination_offset, family):
    def mapped(position, offset):
        return origin + rotation.apply(np.asarray(position) + [*offset, 0])

    separation = WORKCELL_SEPARATION_M if family == "cross_workcell" else 0.
    arrival_slot = .09 if separation else -.08
    objects = [Workpiece("cube", "pad", "env_test_block", "env_test_block_free",
                         "env_test_block__block", "transfer_destination",
                         mapped((.11, .48, .716), source_offset),
                         mapped((arrival_slot + separation, .48, .72), destination_offset), "block", "destination")]
    if family in {"sort", "ordered_stow"}:
        objects.append(Workpiece("cube2", "pad2", "env_transfer_cube2", "env_transfer_cube2_free",
                                 "env_transfer_cube2_geom", "transfer_destination_2",
                                 mapped((.11, .635, .716), source_offset),
                                 mapped((-.08, .635, .72), destination_offset),
                                 "blue_block", "yellow_destination"))
    return objects


def add_workcell(spec, objects, origin, rotation, family, hide_marker, *, box_size=None, box_mass=.08):
    box = mujoco.mjtGeom.mjGEOM_BOX
    table_material = spec.add_material(name="transfer_table_material", rgba=(.3, .3, .3, 1), emission=.8)
    quat = rotation.as_quat(scalar_first=True)
    center = origin + rotation.apply([0, .67, .345])
    spec.worldbody.add_geom(name="transfer_table", type=box, pos=center, quat=quat,
                            size=(.35, .31, .345), material=table_material.name)
    if family == "cross_workcell":
        spec.worldbody.add_geom(name="transfer_table_arrival", type=box,
                                pos=center + rotation.apply([WORKCELL_SEPARATION_M, 0, 0]), quat=quat,
                                size=(.35, .31, .345), material=table_material.name)
    for item in objects:
        materials = {}
        for marker in (item.block_marker, item.pad_marker):
            if marker == hide_marker:
                materials[marker] = table_material.name
            else:
                materials[marker] = spec.add_material(name=f"transfer_{marker}_material",
                                                     rgba=MARKER_RGBA[marker], emission=1.).name
        spec.worldbody.add_geom(name=item.pad_geom, type=box, pos=item.destination - [0, 0, .015],
                                quat=quat, size=(.065, .07, .015), material=materials[item.pad_marker])
        geom = spec.geom(item.block_geom)
        if geom is None:
            body = spec.worldbody.add_body(name=item.body, pos=item.source)
            body.add_freejoint(name=item.joint)
            geom = body.add_geom(name=item.block_geom, type=box, size=(.025, .025, .025), mass=.08)
        geom.material = materials[item.block_marker]
        if box_size is not None:
            geom.size = np.asarray(box_size) / 2
            geom.mass = box_mass
        if family == "ordered_stow":
            # Open-front storage tray with space for a 5 cm cube.
            for index, offset in enumerate(((-.085, 0, 0), (.085, 0, 0), (0, .078, 0))):
                size = (.008, .074, .02) if index < 2 else (.075, .008, .02)
                spec.worldbody.add_geom(name=f"{item.pad_geom}_tray_{index}", type=box,
                                        pos=item.destination + rotation.apply(offset), quat=quat,
                                        size=size, material=table_material.name)
    for geom in spec.geoms:
        if geom.name.startswith("env_atlas_") and geom.group == 1:
            geom.group = 5


def screen_held_route(scene, manifest, origin, rotation):
    """Check the base corridor and arrival table against static room colliders."""
    from scene_reconstruction.navigation import collision_grid

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    grid = collision_grid(model, data, manifest["dimensions"], resolution=.04, radius=0.)
    foot = np.array([(x, y, 0.) for x in np.linspace(0., WORKCELL_SEPARATION_M, 21)
                     for y in (-.08, 0., .08)])
    table = np.array([(WORKCELL_SEPARATION_M + x, y, 0.) for x in np.linspace(-.35, .35, 15)
                      for y in np.linspace(.36, .98, 13)])

    def cells(local):
        points = origin + rotation.apply(local)
        x, y = np.rint(points[:, :2] / grid["resolution"]).astype(int).T
        if (np.any(x < 0) or np.any(y < 0) or np.any(x >= grid["blocked"].shape[1])
                or np.any(y >= grid["blocked"].shape[0])):
            raise ValueError("Held-object route leaves the reconstructed scene")
        return y, x

    clearance = float(np.min(grid["clearance"][cells(foot)]))
    if clearance < .35 or grid["blocked"][cells(table)].any():
        raise ValueError("Cross-workcell route or arrival table overlaps scene obstacles")
    return clearance
