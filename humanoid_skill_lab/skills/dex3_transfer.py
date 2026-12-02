"""Versioned and bounded Dex3 transfer programs."""
import math

from humanoid_skill_lab.provenance import canonical_hash


PICK_FIELDS = {
    "forward_offset_m": (.08, .19),
    "height_offset_m": (.025, .09),
    "lateral_offset_m": (-.04, .04),
    "lift_m": (.12, .22),
}
PLACE_FIELDS = {
    "release_clearance_m": (.025, .065),
    "lateral_adjustment_m": (-.05, .05),
    "carry_seconds": (2.5, 5.0),
}
CARRY_FIELDS = {
    "speed_m_s": (.08, .16),
    "settle_seconds": (.4, 3.),
}


def check_program(program):
    """Validate the full program before it can generate controller targets."""
    required = {"version", "pick", "place"}
    if not isinstance(program, dict) or not required <= set(program) <= required | {"carry"}:
        raise ValueError("A transfer program requires version, pick and place")
    if type(program["version"]) is not int or program["version"] < 0:
        raise ValueError("Invalid transfer program version")
    for name, fields in (("pick", PICK_FIELDS), ("place", PLACE_FIELDS), ("carry", CARRY_FIELDS)):
        action = program.get(name)
        if action is None:
            continue
        optional = {"surface_fit", "contact_retry", "object_overrides", "surface_bias_scale"} if name == "pick" else (
            {"forward_adjustment_m"} if name == "place" else set())
        if not isinstance(action, dict) or not set(fields) <= set(action) <= set(fields) | optional:
            raise ValueError(f"Invalid {name} parameter fields")
        if "surface_fit" in action and type(action["surface_fit"]) is not bool:
            raise ValueError("pick.surface_fit must be a boolean")
        if "surface_bias_scale" in action:
            scale = action["surface_bias_scale"]
            if type(scale) not in (int, float) or not math.isfinite(scale) or not 0.0 <= scale <= 0.65:
                raise ValueError("pick.surface_bias_scale must be between 0.0 and 0.65")
        if "object_overrides" in action:
            overrides = action["object_overrides"]
            if not isinstance(overrides, dict):
                raise ValueError("pick.object_overrides must be a dictionary")
            for obj_name, obj_params in overrides.items():
                if not isinstance(obj_name, str) or not isinstance(obj_params, dict):
                    raise ValueError("Invalid pick.object_overrides entry")
                for field, value in obj_params.items():
                    if field not in PICK_FIELDS:
                        raise ValueError(f"Unsupported pick.object_overrides field: {field}")
                    lower, upper = PICK_FIELDS[field]
                    if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
                        raise ValueError(f"pick.object_overrides.{obj_name}.{field} out of bounds")
        if "forward_adjustment_m" in action:
            adjustment = action["forward_adjustment_m"]
            if type(adjustment) not in (int, float) or not math.isfinite(adjustment) or abs(adjustment) > .04:
                raise ValueError("place.forward_adjustment_m must be within four centimeters")
        if "contact_retry" in action:
            retry = action["contact_retry"]
            if not isinstance(retry, dict) or set(retry) != {"setback_delta_m", "height_delta_m"}:
                raise ValueError("pick.contact_retry requires setback and height adjustments")
            for field, base in (("setback_delta_m", "forward_offset_m"), ("height_delta_m", "height_offset_m")):
                change = retry[field]
                lower, upper = PICK_FIELDS[base]
                if (type(change) not in (float, int) or not math.isfinite(change)
                        or abs(change) > .025 or not lower <= action[base] + change <= upper):
                    raise ValueError(f"pick.contact_retry.{field} exceeds the wrist target envelope")
        for parameter, (lower, upper) in fields.items():
            value = action[parameter]
            if type(value) not in (float, int) or not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"{name}.{parameter} must be between {lower} and {upper}")
    return program


def action_version(program, name):
    """Bind an operator to the exact action and the version that supplied it."""
    contract = {"skill": name, "version": program["version"], "parameters": program[name]}
    return {**contract, "sha256": canonical_hash(contract)}
