"""Coordinate a right-to-left Dex3 transfer from a joint lift plan."""

import copy

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_skill_lab.skills.joint_lift import JointLift, PROFILES, blend, kd, kp

# Robot-relative rendezvous (m), palm yaw (rad), palm reach and vertical
# offset (m), and three digit flexions (rad). Shared across all scenes.
RECEIVE = {
    "round": (
        0.45924836,
        -0.05851615,
        0.14181774,
        -0.9907877,
        0.18053048,
        -0.03726867,
        0.583793,
        0.05271182,
        0.3108611,
    ),
    "cylindrical": (
        0.41552406,
        -0.05291155,
        0.21828903,
        -1.17905959,
        0.15513916,
        -0.06991838,
        0.07710814,
        0.24831801,
        0.73595134,
    ),
    "rectangular": (
        0.34485555,
        -0.02963332,
        0.12144768,
        -1.16090539,
        0.14897972,
        -0.08480245,
        -0.10521428,
        0.14976733,
        0.89093585,
    ),
    "elongated": (
        0.33530998,
        -0.04632483,
        0.09511291,
        -0.54277783,
        0.17383208,
        -0.10941035,
        0.47693367,
        0.08660458,
        1.33779342,
    ),
}


def segment(a, b, steps):
    return np.array([blend(a, b, (j + 1) / steps) for j in range(steps)])


def receive(ctrl, label):
    """Present the payload to a cupped left hand, release and withdraw."""
    shape = next(
        (word for word in ("rectangular", "cylindrical") if word in label.split()),
        "elongated" if "banana" in label.split() else "round",
    )
    p = PROFILES[shape]
    x, y, z, yaw, reach, drop, thumb, curl, tip = RECEIVE[shape]
    meet = np.array([x, y, z])
    orientation = Rotation.from_euler("ZYX", [p[3], p[4], -np.pi / 2 + p[14]])
    pos = meet + Rotation.from_euler("z", p[3]).apply([-p[0], -p[1], p[2]])
    last = ctrl.commands[-1].copy()
    present = last.copy()
    # Both arms solve against the same trunk pose at the handoff.
    right = copy.copy(ctrl)
    right.ax, right.av, right.lo, right.hi = [
        a[3:] for a in (ctrl.ax, ctrl.av, ctrl.lo, ctrl.hi)
    ]
    present[12:15] = [0.0, 0.0, 0.06]
    right.d.qpos[ctrl.ax[:3]] = present[12:15]
    present[29:36], _ = right.solve(last[29:36], pos, orientation)
    ctrl.d.qpos[ctrl.ax] = present[ctrl.idx]
    left = JointLift(
        ctrl.model,
        [ctrl.model.joint(int(j)).name for j in ctrl.model.actuator_trnid[:, 0]],
        ctrl.initial,
    )
    left.d.qpos[ctrl.ax] = present[ctrl.idx]
    left.w = ctrl.model.body("left_wrist_yaw_link").id
    left.ax = left.qa[15:22]
    left.av = left.vd[15:22]
    left.lo, left.hi = ctrl.model.jnt_range[ctrl.model.actuator_trnid[15:22, 0]].T
    rot = Rotation.from_euler("ZYX", [yaw, 0, -np.pi / 2])
    goal = meet + Rotation.from_euler("z", yaw).apply([-reach, 0, drop])
    arm = np.array([-0.75, 0.5, -0.55, 0.8, -0.8, 0, -0.3])
    ready = present.copy()
    ready[15:22] = [0.35, 1.05, 0, -0.92, 0.35, 0, 0]
    ready[22:29] = [0, thumb, 0.7, -curl, -tip, -curl, -tip]
    approach = ready.copy()
    arm, _ = left.solve(arm, goal + [0, 0.13, -0.014], rot)
    approach[15:22] = arm
    cup = approach.copy()
    cup[15:22], _ = left.solve(arm, goal, rot)
    release = cup.copy()
    release[-7:] = [p[15], *p[5:9], *p[7:9]]
    retreat = release.copy()
    retreat[29:36], _ = right.solve(
        present[29:36], pos + [0, -0.035, 0.09], orientation
    )
    retreat[12:15] = present[12:15]
    # Start bringing the receiving hand up during the lift.
    before = ctrl.commands[:930].copy()
    move = np.concatenate([segment(last, present, 160), segment(present, present, 130)])
    leftpath = np.concatenate(
        [
            segment(last, ready, 170),
            segment(ready, approach, 155),
            segment(approach, cup, 95),
        ]
    )
    before[-130:, 15:29] = leftpath[:130, 15:29]
    move[:, 15:29] = leftpath[130:, 15:29]
    ctrl.commands = np.concatenate(
        [
            before,
            move,
            segment(cup, release, 85),
            segment(release, retreat, 120),
            segment(retreat, retreat, 250),
        ]
    )
    # Add the receiving arm to the gravity-compensated servo at 4 s.
    servo = ReceiverServo(ctrl, left.av)
    ctrl.torque = servo.torque


class ReceiverServo:
    def __init__(self, ctrl, indices):
        self.ctrl = ctrl
        self.original = ctrl.torque
        self.indices = indices
        self.block = np.ix_(indices, indices)

    def torque(self, q, step):
        ctrl = self.ctrl
        u = self.original(q, step)
        if step < 800:
            return u
        v = ctrl.d.qvel[self.indices]
        mat = ctrl.full[self.block]
        pd = kp[3:] * (ctrl.commands[step, 15:22] - q[15:22]) - kd[3:] * v
        u[15:22] = (
            mat @ np.linalg.solve(mat + np.diag(kd[3:] * 0.005), pd)
            + ctrl.d.qfrc_bias[self.indices]
        )
        return np.clip(u, *ctrl.model.actuator_ctrlrange.T)
