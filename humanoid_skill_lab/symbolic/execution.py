"""Execute symbolic plans against measurements from a continuous session."""
from .planner import plan
from .predicates import parse
from humanoid_skill_lab.types import Truth


def execute(observe, invoke, goals, operators, *, ordered_goals=(), max_steps=8):
    """Observe fresh predicates around each dispatch and return an execution trace.

    The host owns the continuous session. A dispatch returns True only when its
    independent action assessment passes.
    """
    goals = frozenset(goals)
    milestones = tuple(frozenset(group) for group in ordered_goals)
    for atom in goals.union(*milestones):
        if any(argument.startswith("?") for argument in parse(atom)[1]):
            raise ValueError("Execution goals must be grounded")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("Execution requires a positive step budget")

    trace = []
    for target in (*milestones, goals):
        remaining = max_steps - len(trace)
        route = plan(observe(), target, operators, max_depth=remaining)
        if route is None:
            return {"status": "no_plan", "steps": trace}
        for operator in route:
            before = observe()
            step = {"skill": operator.skill, "version": operator.version,
                    "bindings": dict(operator.bindings)}
            trace.append(step)
            blocked = sorted(atom for atom in operator.preconditions
                             if before.get(atom) != Truth.TRUE)
            if blocked:
                step["blocked_preconditions"] = blocked
                return {"status": "precondition_unmet", "steps": trace}
            if invoke(operator) is not True:
                return {"status": "action_failed", "steps": trace}
            after = observe()
            expected = {atom: Truth.FALSE for atom in operator.delete}
            expected.update({atom: Truth.TRUE for atom in operator.add})
            unverified = sorted(atom for atom, truth in expected.items()
                                if after.get(atom) != truth)
            if unverified:
                step["unverified_effects"] = unverified
                return {"status": "effect_unverified", "steps": trace}
        observed = observe()
        if any(observed.get(atom) != Truth.TRUE for atom in target):
            return {"status": "goal_unverified", "steps": trace}
    return {"status": "success", "steps": trace}
