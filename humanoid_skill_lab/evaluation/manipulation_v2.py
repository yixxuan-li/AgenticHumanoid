"""Independent outcome measurements for reconstructed manipulation experiments."""

import numpy as np

from humanoid_skill_lab.integrations import tabletop


class ManipulationEvaluator:
    """One-way observer. No return values enter the agent or its actuation."""

    def __init__(self, model, data, case):
        self.case = case
        self.model = model
        self.base = data.body("pelvis").xpos.copy()
        self.axes = data.body("pelvis").xmat.reshape(3, 3).copy()
        task = case["task"]
        target = {"locomotion": "pelvis", "cart_push": "env_cart"}.get(task, "env_pick_" + case["object"])
        self.body = model.body(target).id
        self.start = data.xpos[self.body].copy()
        self.touch = self.hold = self.best = self.settle = 0.0
        self.fell = self.contacted = False
        self.vertices = tabletop.vertices(case["object"]) if task in ("pick_place", "handoff") else None
        self.precision = None
        self.travel = self.forward = self.lateral = 0.0

    def sample(self, data):
        model, case = self.model, self.case
        dt = model.opt.timestep
        pos = data.xpos[self.body]
        self.fell |= bool(data.body("pelvis").xpos[2] < 0.45 or data.body("pelvis").xmat[8] < 0.65)
        self.travel = float((data.body("pelvis").xpos - self.base) @ self.axes[:, 0])
        self.forward, self.lateral = ((pos - self.start) @ self.axes)[:2]
        hands, contacts = set(), set()
        for c in data.contact:
            if self.body not in model.geom_bodyid[c.geom]:
                continue
            for g in c.geom:
                name = model.body(int(model.geom_bodyid[g])).name
                if "_hand_" in name:
                    hands.add(name.split("_")[0])
                contacts.add(model.geom(int(g)).name)
        grasp = len(hands) >= (2 if case["task"] == "bimanual_carry" else 1)
        self.contacted |= grasp
        self.touch = self.touch + dt if grasp else 0.0
        self.hold = self.hold + dt if grasp and pos[2] - self.start[2] >= 0.05 else 0.0
        self.best = max(self.best, self.hold)
        # A payload can start on the requested support. Never score the
        # resting start pose as release evidence or placement precision.
        if case["task"] not in ("pick_place", "handoff") or self.best < 1.0:
            return
        support = (
            "receiver"
            if case["task"] == "handoff"
            else ("env_tabletop_tray" if case["relation"] == "inside" else "env_calibrated_desk_top")
        )
        correct = support in contacts
        reference = "cup" if case["relation"] == "beside" and case["task"] == "pick_place" else support
        geom = data.geom(reference)
        local = (pos - geom.xpos) @ geom.xmat.reshape(3, 3)
        self.precision = float(np.linalg.norm(local[:2]))
        if reference == "cup":
            correct &= 0.065 <= self.precision <= 0.20
        else:
            vertices = self.vertices @ data.xmat[self.body].reshape(3, 3).T
            extent = np.max(abs(local + vertices @ geom.xmat.reshape(3, 3)), axis=0)
            correct &= np.all(extent[:2] <= model.geom(reference).size[:2])
        dof = model.jnt_dofadr[model.body_jntadr[self.body]]
        stable = np.linalg.norm(data.qvel[dof : dof + 3]) < 0.03
        self.settle = self.settle + dt if correct and not hands and stable else 0.0

    def metrics(self):
        task = self.case["task"]
        ok = {
            "locomotion": self.travel >= 0.25 and abs(self.lateral) < 0.15,
            "stationary_grasp": self.touch >= 0.25,
            "lift_hold": self.hold >= 1.0,
            "ground_pickup": self.hold >= 1.0,
            "bimanual_carry": self.hold >= 1.0 and self.travel >= 0.25,
            "cart_push": self.contacted and self.forward >= 0.10 and abs(self.lateral) < 0.06,
            "pick_place": self.best >= 1.0 and self.settle >= 0.25,
            "handoff": self.best >= 1.0 and self.settle >= 0.25,
        }[task]
        return {
            "physical_success": bool(ok and not self.fell),
            "fell": self.fell,
            "contact": self.contacted,
            "max_hold_s": self.best,
            "final_hold_s": self.hold,
            "settled_s": self.settle,
            "placement_center_distance_m": self.precision if self.settle >= 0.25 else None,
            "object_forward_m": self.forward,
            "lateral_m": self.lateral,
            "base_forward_m": self.travel,
        }
