"""Feedback stage interpreter. No eval, exec, imports, or simulator handles."""
from .schema import ADAPTIVE_PRIMITIVES, check
from .primitives import start
from humanoid_skill_lab.types import BeliefState, Truth


def onboard_program_unavailable(program):
    """Return a preflight rejection for recipes that require retired inputs."""
    primitives = {stage["primitive"] for stage in program["stages"]}
    if "snapshot" in primitives:
        return "spatial_memory_unavailable"
    if primitives & ({"navigate_waypoint", "move_root_world"} | ADAPTIVE_PRIMITIVES):
        return "onboard_navigation_unavailable"
    if "move_hand_world" in primitives:
        return "onboard_manipulation_unavailable"
    return None


def validate_onboard_belief(belief, now):
    if (not isinstance(belief, BeliefState) or not 0. <= now - belief.timestamp <= .25
            or belief.root_position is not None or "robot_root" in belief.poses
            or any(pose.source != "camera" or pose.frame not in {"camera_optical", "robot_base"}
                   or pose.timestamp != belief.timestamp for pose in belief.poses.values())):
        raise ValueError(
            "Skill protocol requires current onboard robot-relative observations (invalid, stale, or privileged belief)"
        )
    return belief


class SkillRuntime:
    def __init__(self, program, provider):
        self.program = check(program)
        self.provider = provider
        self.stages = {s["id"]: s for s in self.program["stages"]}
        self.stage = None
        self.next_id = program["stages"][0]["id"]
        self.visits = 0
        self.started = 0.
        self.outcome = "running"
        self.reason = None
        self.events = []
        self.unavailable_reason = onboard_program_unavailable(self.program)

    def update(self, now, belief):
        if self.outcome != "running":
            return
        try:
            if self.unavailable_reason is not None:
                raise ValueError(self.unavailable_reason)
            validate_onboard_belief(belief, now)
        except ValueError as error:
            self.outcome, self.reason = "failure", str(error)
            self.events.append({"timestamp": now, "event": "primitive_rejected", "reason": self.reason})
            return
        if self.stage is None:
            if self.next_id is None:
                self.outcome = "completed"
                return
            if self.visits >= self.program["max_transitions"]:
                self.outcome, self.reason = "failure", "transition_budget_exhausted"
                return
            self.stage = self.stages[self.next_id]
            self.started = now
            self.visits += 1
            try:
                decision = start(self.stage, belief, self.provider, now, self.program.get("frame", "world"))
                if decision is not None:
                    self.events.append({"timestamp": now, "event": "adaptive_decision", "stage": self.stage["id"], **decision})
            except ValueError as error:
                self.outcome, self.reason = "failure", str(error)
                self.events.append({"timestamp": now, "event": "primitive_rejected", "reason": self.reason})
                return
            self.events.append({"timestamp": now, "event": "stage_started", "stage": self.stage["id"]})
        elapsed = now-self.started
        condition = self.stage.get("success_when")
        if condition and belief.query(condition, now) == Truth.TRUE:
            done, event = True, "condition_satisfied"
        elif not condition and elapsed+1e-8 >= self.stage["parameters"]["duration"]:
            done, event = True, "duration_complete"
        elif elapsed+1e-8 >= self.stage.get("timeout", self.stage["parameters"]["duration"]+1):
            self.events.append({"timestamp": now, "event": "stage_timeout", "stage": self.stage["id"]})
            if "on_timeout" not in self.stage:
                self.outcome, self.reason = "timeout", "stage_timeout"
                return
            self.next_id, self.stage = self.stage["on_timeout"], None
            return
        else:
            return
        if done:
            self.events.append({"timestamp": now, "event": event, "stage": self.stage["id"]})
            self.next_id, self.stage = self.stage.get("next"), None
