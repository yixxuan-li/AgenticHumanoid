"""Strict JSON DSL. Bounded transitions ensure all programs terminate."""
from copy import deepcopy
import json
import math

PRIMITIVES = {"wait", "move_hand_relative", "move_hand_world", "retract_hand", "set_body_height", "move_root_world", "observe"}
ADAPTIVE_PRIMITIVES = {"adapt_push_stance", "orient_to_pose"}
V3_PRIMITIVES = ADAPTIVE_PRIMITIVES | {"navigate_waypoint"}
PRIMITIVES.update({"snapshot", *V3_PRIMITIVES})
REFERENCES = {"object", "target", "waypoint_1", "waypoint_2"}


class ValidationError(ValueError):
    pass


def number(x, low, high):
    return type(x) in (int, float) and math.isfinite(x) and low <= x <= high


def check(program):
    def require(condition, message):
        if not condition:
            raise ValidationError(message)
    require(isinstance(program, dict), "Program must be an object")
    required = {"name", "version", "max_transitions", "stages"}
    require(required <= set(program) <= required | {"frame"}, "Unexpected or missing program fields")
    require(isinstance(program.get("frame", "world"), str) and program.get("frame", "world") in {"world", "episode"}, "Unknown program coordinate frame")
    require(isinstance(program["name"], str) and program["name"].isidentifier(), "Invalid skill name")
    require(type(program["version"]) is int and program["version"] >= 1, "Version must be positive integer")
    require(type(program["max_transitions"]) is int and 1 <= program["max_transitions"] <= 64, "Transition budget must be 1..64")
    stages = program["stages"]
    require(isinstance(stages, list) and 1 <= len(stages) <= 40, "Expected 1..40 stages")
    ids = []
    for stage in stages:
        require(isinstance(stage, dict), "Stage must be an object")
        require(set(stage) <= {"id", "primitive", "parameters", "next", "success_when", "on_timeout", "timeout"}, "Unknown stage field")
        require({"id", "primitive", "parameters"} <= set(stage), "Missing stage fields")
        require(isinstance(stage["id"], str) and stage["id"].isidentifier(), "Invalid stage id")
        ids.append(stage["id"])
        primitive = stage["primitive"]
        require(isinstance(primitive, str) and primitive in PRIMITIVES, "Primitive is not allowlisted")
        p = stage["parameters"]
        require(isinstance(p, dict), "Parameters must be an object")
        fields = {"wait": {"duration"}, "observe": {"duration"}, "snapshot": {"references", "duration"}, "set_body_height": {"height", "duration"},
                  "move_root_world": {"position", "duration", "quaternion_wxyz"},
                  "adapt_push_stance": {"duration", "gain", "deadband", "reach_x", "push_offset", "goal", "nominal_forward"},
                  "orient_to_pose": {"duration", "reference", "max_yaw"},
                  "navigate_waypoint": {"duration", "position"},
                  "move_hand_relative": {"reference", "offset", "duration", "hand", "quaternion_wxyz", "offset_frame", "direction_references", "max_pose_age"},
                  "move_hand_world": {"position", "duration", "hand", "quaternion_wxyz"},
                  "retract_hand": {"offset", "duration", "hand"}}[primitive]
        require(set(p) <= fields, "Unexpected primitive parameter")
        require(number(p.get("duration"), .1, 12), "Duration must be 0.1..12 s")
        require(number(stage.get("timeout", p["duration"]+1), p["duration"], 15), "Invalid stage timeout")
        if "hand" in fields:
            require(isinstance(p.get("hand", "right"), str) and p.get("hand", "right") in {"left", "right"}, "Unknown hand")
        if primitive in {"move_hand_relative", "retract_hand", "move_hand_world"}:
            key = "position" if primitive == "move_hand_world" else "offset"
            require(isinstance(p.get(key), list) and len(p[key]) == 3 and all(number(x, -1.5, 1.5) for x in p[key]), "Invalid target vector")
        if primitive == "move_hand_relative":
            allowed = REFERENCES | {"snapshot_"+r for r in REFERENCES}
            require(isinstance(p.get("reference"), str) and p.get("reference") in allowed, "Unknown pose reference")
            require(isinstance(p.get("offset_frame", "program"),str) and p.get("offset_frame", "program") in {"program", "goal"}, "Unknown offset frame")
            require(number(p.get("max_pose_age", .25), .1, 30), "Pose memory age must be 0.1..30 seconds")
            require(p["reference"].startswith("snapshot_") or p.get("max_pose_age", .25) <= .25, "Live pose freshness cannot be relaxed")
            if p.get("offset_frame") == "goal":
                refs = p.get("direction_references")
                require(isinstance(refs, list) and len(refs) == 2 and all(isinstance(r,str) and r in allowed for r in refs), "Goal frame needs two declared pose references")
            else:
                require("direction_references" not in p, "Direction references require goal frame")
        if primitive == "snapshot":
            refs = p.get("references")
            require(isinstance(refs,list) and 1 <= len(refs) <= 4 and all(isinstance(r,str) and r in REFERENCES for r in refs) and len(set(refs)) == len(refs), "Invalid snapshot references")
        if primitive == "set_body_height":
            require(number(p.get("height"), .60, .85), "Height outside validated exploration envelope")
        if primitive == "adapt_push_stance":
            require(program.get("frame") == "episode", "Adaptive stance requires the episode frame")
            require(number(p.get("gain"), .1, 1.) and number(p.get("deadband"), .005, .05)
                    and number(p.get("reach_x"), .44, .55) and number(p.get("push_offset"), -.12, -.04)
                    and p["duration"] >= 1., "Adaptive stance parameters exceed the benchmark envelope")
            require(isinstance(p.get("goal", "target"), str) and p.get("goal", "target") in REFERENCES - {"object"}
                    and number(p.get("nominal_forward", 0.), 0., .2), "Invalid stance goal or nominal root advance")
        if primitive == "orient_to_pose":
            require(program.get("frame") == "episode" and p["duration"] >= 1., "Adaptive orientation requires the episode frame and duration >= 1 s")
            require(isinstance(p.get("reference"), str) and p.get("reference") in REFERENCES
                    and number(p.get("max_yaw"), .1, .55), "Invalid orientation reference or yaw bound")
        if primitive == "navigate_waypoint":
            v = p.get("position")
            require(program.get("frame") == "episode" and p["duration"] >= 2.,
                    "Navigation needs the episode frame and duration >= 2 s")
            require(isinstance(v, list) and len(v) == 2 and all(number(x, -2., 2.) for x in v),
                    "Navigation waypoint must be within the 2 m episode envelope")
        if primitive == "move_root_world":
            v = p.get("position")
            require(isinstance(v, list) and len(v) == 3 and number(v[0], -.1, .3)
                    and number(v[1], -.15, .15) and number(v[2], .60, .85), "Root target outside exploration envelope")
        if "quaternion_wxyz" in p:
            q = p["quaternion_wxyz"]
            require(isinstance(q, list) and len(q) == 4 and all(number(x, -1, 1) for x in q) and abs(sum(x*x for x in q)-1) < 1e-4, "Invalid orientation")
            if primitive == "move_root_world":
                require(abs(q[1])+abs(q[2]) < 1e-6 and abs(2*math.atan2(q[3],q[0])) <= .65,
                        "Root orientation must be upright with yaw within 0.65 rad of the program frame")
        if "success_when" in stage:
            conditions={f"object_in_region(object,{r})" for r in REFERENCES if r != "object"} | {f"visible({r})" for r in REFERENCES} | {f"poses_available(object,{r})" for r in REFERENCES if r != "object"} | {"hand_free(right)"}
            require(isinstance(stage["success_when"], str) and stage["success_when"] in conditions, "Unknown condition")
    require(len(ids) == len(set(ids)), "Duplicate stage ids")
    for stage in stages:
        for key in ("next", "on_timeout"):
            require(stage.get(key) is None or stage[key] in ids, "Dangling transition")
    # Every visit is bounded by timeout; loops consume the global transition budget.
    require(program["max_transitions"] * max(s.get("timeout", s["parameters"]["duration"]+1) for s in stages) <= 240,
            "Program worst-case duration exceeds 240 seconds")
    return deepcopy(program)


def load(path):
    with open(path) as stream:
        return check(json.load(stream))
