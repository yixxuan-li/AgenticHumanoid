"""Ground validated Dex3 actions against a continuous transfer session."""
from dataclasses import replace

import numpy as np

from humanoid_skill_lab.evaluation.dex3_transfer import evaluate_transfer
from humanoid_skill_lab.provenance import canonical_hash
from humanoid_skill_lab.skills.dex3_transfer import action_version
from humanoid_skill_lab.types import Truth
from .execution import execute
from .planner import ground
from .predicates import parse
from .tasks import screen_task


def transfer_operators(knowledge, program, pairs=(("cube", "pad"),), *, cross_workcell=False):
    rules = knowledge["rules"]
    if canonical_hash(rules) != knowledge["sha256"]:
        raise ValueError("Knowledge snapshot digest mismatch")
    operators = []
    for rule in rules:
        name = rule["skill"]
        enabled = {"pick", "place", "carry"} if cross_workcell else {"pick", "place"}
        if name not in enabled or program.get(name) is None or rule["status"] != "validated":
            continue
        if rule["evidence"].get("action_sha256") != action_version(program, name)["sha256"]:
            raise ValueError(f"Rule evidence does not match the supplied {name} program")
        for operator in ground(rule, {}, {name: program["version"]}):
            for workpiece, target in pairs:
                bindings = {"cube": workpiece, "pad": target}

                def terms(atoms):
                    mapped = set()
                    for atom in atoms:
                        predicate, arguments = parse(atom)
                        values = ",".join(bindings.get(argument, argument) for argument in arguments)
                        mapped.add(f"{predicate}({values})")
                    return frozenset(mapped)

                preconditions = terms(operator.preconditions)
                if cross_workcell and name == "place":
                    preconditions |= {"robot_at(destination)"}
                operators.append(replace(operator, bindings=(("object", workpiece), ("target", target)),
                                         preconditions=preconditions, add=terms(operator.add),
                                         delete=terms(operator.delete)))
    return operators


def execute_transfer(task, knowledge, program, dispatch, samples, observations, pieces, fallen, *, base_goal=None):
    operators = transfer_operators(knowledge, program, [(item.name, item.target) for item in pieces],
                                   cross_workcell=base_goal is not None)
    by_name = {item.name: item for item in pieces}

    def assessed(item):
        return evaluate_transfer({**samples[item.name], "fall": fallen()}, item.destination, base_goal=base_goal)

    def observe():
        if not samples[pieces[0].name]["position"]:
            return {}
        episode_steps = len(samples[pieces[0].name]["position"])
        recent = [item for item in observations if item["time_s"] >= max(0, .02 * episode_steps - 1)]
        held_samples = 6
        free = not any(any(values["hand_contact"][-held_samples:]) for values in samples.values())
        result = {"hand_free(right)": Truth.TRUE if free else Truth.FALSE}
        if base_goal is not None:
            base = samples[pieces[0].name]["base_xy"]
            result["robot_at(source)"] = Truth.TRUE if np.linalg.norm(base[-1] - base[0]) < .12 else Truth.FALSE
            result["robot_at(destination)"] = Truth.TRUE if np.linalg.norm(base[-1] - base_goal) < .12 else Truth.FALSE
        for item in pieces:
            data = samples[item.name]
            position = np.asarray(data["position"])
            height = position[-held_samples:, 2] - position[0, 2]
            holding = (len(height) == held_samples and np.all(height > .075)
                       and all(data["thumb_contact"][-held_samples:]))
            result[f"holding(right,{item.name})"] = Truth.TRUE if holding else Truth.FALSE if free else Truth.UNKNOWN
            result[f"object_in_region({item.name},{item.target})"] = (
                Truth.TRUE if assessed(item)["success"] else Truth.FALSE)
            for name, marker in ((item.name, item.block_marker), (item.target, item.pad_marker)):
                seen = any(observation.get(marker) is not None for observation in recent)
                result[f"visible({name})"] = Truth.TRUE if seen else Truth.UNKNOWN
        return result

    assessment = screen_task(task, observe(), operators)
    if assessment["status"] != "feasible":
        return {"status": "no_plan", "steps": [], "screen": assessment}

    def invoke(operator):
        item = by_name[dict(operator.bindings)["object"]]
        if not dispatch(operator.skill, item):
            return False
        report = assessed(item)
        if operator.skill == "pick":
            return (report["safe"] and "lift" in report["gate_times_s"]
                    and observe()[f"holding(right,{item.name})"] == Truth.TRUE)
        if operator.skill == "carry":
            return report["safe"] and "held_navigation" in report["gate_times_s"]
        return report["success"]

    return {**execute(observe, invoke, task["goals"], operators,
                      ordered_goals=task.get("ordered_goals", [])), "screen": assessment}
