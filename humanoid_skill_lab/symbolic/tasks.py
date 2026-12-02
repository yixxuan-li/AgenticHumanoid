"""Screen structured task proposals against frozen operators."""
from .planner import apply_effects, consistent, plan


def screen_task(task, initial, operators, *, max_steps=8):
    """Return symbolic feasibility and required horizon without running physics."""
    instruction = task.get("instruction")
    goals = task.get("goals")
    ordered = task.get("ordered_goals", [])
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Task requires an instruction")
    if not isinstance(ordered, list):
        raise ValueError("Ordered goals must be a list of goal groups")
    supported = {atom for operator in operators for atom in operator.add}
    for group in [*ordered, goals]:
        if (not isinstance(group, list) or not group
                or any(not isinstance(atom, str) or atom not in supported for atom in group)
                or len(group) != len(set(group)) or not consistent(group)):
            raise ValueError("Goal group must contain distinct, consistent, supported atoms")

    state = dict(initial)
    steps = 0
    for group in [*ordered, goals]:
        route = plan(state, group, operators, max_depth=max_steps - steps)
        if route is None:
            return {"status": "infeasible", "steps": None}
        for operator in route:
            state = apply_effects(state, operator)
        steps += len(route)
    return {"status": "feasible", "steps": steps}
