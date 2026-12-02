"""Realistic PBR-style materials and indoor lighting for Unitree G1 in Gaussian scenes."""
import mujoco


_DARK_CHASSIS_KEYWORDS = (
    "pelvis",
    "head_link",
    "logo_link",
    "waist_",
    "hip_pitch",
    "shoulder_pitch",
    "ankle_roll",
)

_DEX3_GRIP_KEYWORDS = (
    "hand_thumb_1",
    "hand_thumb_2",
    "hand_index_1",
    "hand_middle_1",
)

_DEX3_PALM_KEYWORDS = (
    "hand_palm",
    "hand_thumb_0",
    "hand_index_0",
    "hand_middle_0",
)


def _is_robot_geom(geom):
    parent = geom.parent
    if parent is None or parent.name == "world":
        return False
    return not parent.name.startswith("env_")


def _classify_robot_material(geom):
    mesh = (geom.meshname or "").lower()
    body = (geom.parent.name if geom.parent else "").lower()
    label = f"{body} {mesh}"
    if any(token in label for token in _DEX3_GRIP_KEYWORDS):
        return "g1_dex3_grip"
    if any(token in label for token in _DEX3_PALM_KEYWORDS):
        return "g1_dex3_palm"
    if "pelvis_contour" in label:
        return "g1_shell_metal"
    if any(token in label for token in _DARK_CHASSIS_KEYWORDS):
        return "g1_dark_chassis"
    if float(geom.rgba[0]) < 0.35 and float(geom.rgba[1]) < 0.35 and float(geom.rgba[2]) < 0.35:
        return "g1_dark_chassis"
    return "g1_shell_metal"


def _ensure_material(spec, name, *, rgba, specular, shininess, emission=0.0, reflectance=0.0):
    existing = next((mat for mat in spec.materials if mat.name == name), None)
    if existing is None:
        existing = spec.add_material(name=name)
    existing.rgba = rgba
    existing.specular = specular
    existing.shininess = shininess
    existing.emission = emission
    existing.reflectance = reflectance
    return existing


def enhance_robot_and_lighting(spec):
    """Apply realistic lighting, shadows, and G1 visual materials without changing collision physics.

    Moves duplicate robot collision geoms (group 0) to collision-only group 3 so RGB ray-tracing
    renders only the smooth visual STL meshes (group 1) without Z-fighting or collision primitives,
    and replaces flat unlit emission with shaded metallic/anodized/grip materials under indoor lights.
    """
    spec.visual.headlight.active = 1
    spec.visual.headlight.ambient[:] = [0.12, 0.12, 0.13]
    spec.visual.headlight.diffuse[:] = [0.14, 0.14, 0.15]
    spec.visual.headlight.specular[:] = [0.08, 0.08, 0.09]

    existing_lights = {light.name for light in spec.lights}
    if "indoor_key_light" not in existing_lights:
        spec.worldbody.add_light(
            name="indoor_key_light",
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=[3.0, 2.0, 4.5],
            dir=[0.35, -0.35, -0.87],
            diffuse=[0.62, 0.60, 0.57],
            specular=[0.35, 0.35, 0.35],
            ambient=[0.04, 0.04, 0.05],
            castshadow=True,
        )
    if "indoor_fill_light" not in existing_lights:
        spec.worldbody.add_light(
            name="indoor_fill_light",
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=[-2.0, 4.0, 3.5],
            dir=[-0.55, 0.45, -0.70],
            diffuse=[0.24, 0.27, 0.31],
            specular=[0.10, 0.11, 0.13],
            ambient=[0.02, 0.02, 0.03],
            castshadow=False,
        )
    if "indoor_rim_light" not in existing_lights:
        spec.worldbody.add_light(
            name="indoor_rim_light",
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=[0.0, -3.0, 3.0],
            dir=[0.15, 0.75, -0.64],
            diffuse=[0.14, 0.14, 0.16],
            specular=[0.16, 0.16, 0.18],
            ambient=[0.0, 0.0, 0.0],
            castshadow=False,
        )

    _ensure_material(
        spec,
        "g1_shell_metal",
        rgba=(0.68, 0.70, 0.73, 1.0),
        specular=0.45,
        shininess=0.45,
        emission=0.0,
        reflectance=0.03,
    )
    _ensure_material(
        spec,
        "g1_dark_chassis",
        rgba=(0.14, 0.15, 0.17, 1.0),
        specular=0.38,
        shininess=0.40,
        emission=0.0,
        reflectance=0.02,
    )
    _ensure_material(
        spec,
        "g1_dex3_palm",
        rgba=(0.50, 0.52, 0.56, 1.0),
        specular=0.42,
        shininess=0.42,
        emission=0.0,
        reflectance=0.02,
    )
    _ensure_material(
        spec,
        "g1_dex3_grip",
        rgba=(0.18, 0.20, 0.23, 1.0),
        specular=0.22,
        shininess=0.22,
        emission=0.0,
        reflectance=0.0,
    )

    # Track bodies that already have a visual mesh (group 1) so duplicate group 0 collision geoms
    # can safely be moved to collision-only group 3 without hiding any visual link.
    bodies_with_visual = {
        geom.parent.name
        for geom in spec.geoms
        if _is_robot_geom(geom) and geom.group == 1
    }

    for geom in spec.geoms:
        if not _is_robot_geom(geom):
            continue
        is_collision = geom.contype != 0 or geom.conaffinity != 0
        if geom.group == 0 and is_collision and geom.parent.name in bodies_with_visual:
            geom.group = 3
            continue
        if geom.group in (0, 1):
            geom.material = _classify_robot_material(geom)
            # MuJoCo Warp uses mat_rgba only when geom_rgba is the default sentinel (0.5, 0.5, 0.5, 1.0).
            geom.rgba = (0.5, 0.5, 0.5, 1.0)
