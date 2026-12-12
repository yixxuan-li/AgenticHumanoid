"""Fixed-base Dex3 grasp. Convert a single head frame to encoder references."""

import mujoco as m
import numpy as np
from scipy.spatial.transform import Rotation as R
from humanoid_skill_lab.perception.relative_target import camera_optical_in_base
from humanoid_skill_lab.perception.tabletop_color import raised_target, supported_center

# Wrist standoff, lateral offset and height (m), yaw and pitch (rad),
# open and closed thumb/finger flexions (four each), thumb delay (s),
# roll correction and thumb opposition (rad). All offsets are grasp-relative.
PROFILES = {
    "round": np.array(
        [
            0.09939981,
            -0.01900296,
            0.17508602,
            -0.22191553,
            0.3246871,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.58368402,
            -1.29485967,
            1.04078892,
            1.02886413,
            0.23003941,
            -0.14911427,
            0.02158297,
        ]
    ),
    "cylindrical": np.array(
        [
            0.11581435,
            -0.01146855,
            0.18427356,
            -0.22160659,
            0.28885454,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.9066479,
            -1.35279979,
            0.94175344,
            1.13495863,
            0.56448003,
            -0.20499877,
            0.00621412,
        ]
    ),
    "rectangular": np.array(
        [
            0.10940535,
            -0.0095304,
            0.17493627,
            -0.19847955,
            0.3311582,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.65714309,
            -1.46136626,
            0.92854536,
            1.12906712,
            0.58,
            -0.23166971,
            1.537e-05,
        ]
    ),
    "elongated": np.array(
        [
            0.09676501,
            0.03363842,
            0.11506013,
            -1.92411306,
            0.36107058,
            0.40120893,
            -0.43505627,
            0.36144506,
            0.46102383,
            -0.75035178,
            -1.77427483,
            1.03278517,
            1.32137007,
            0.18416838,
            0.47792265,
            -0.0935216,
        ]
    ),
}


def plan(cal, names, obs, label, observed_support_height, fit_round_rgbd):
    shape = next(
        (k for k in ("cylindrical", "rectangular") if k in label.split()),
        "elongated" if "banana" in label.split() else "round",
    )
    org, axes = camera_optical_in_base(cal, "head_rgbd", names, obs)
    mask = raised_target(obs, label.split()[0], org, axes)
    if not mask.any():
        return None, "pregrasp:missing_object"
    y, x = np.nonzero(mask)
    k = obs.intrinsics
    z = obs.depth[mask]
    pts = (
        np.column_stack(((x - k[0, 2]) * z / k[0, 0], (y - k[1, 2]) * z / k[1, 1], z))
        @ axes.T
        + org
    )
    pt = np.median(pts, axis=0)
    support = observed_support_height(obs, org, axes, pt, ignore_marker=True)
    if support is None:
        return None, "pregrasp:unobserved_support"
    if shape == "round":
        fit = fit_round_rgbd(obs, org, axes, pt, np.median(z), mask)
        center = fit[0] if fit is not None else None
    elif shape == "elongated":
        center = np.mean(np.percentile(pts, [1, 99], axis=0), axis=0)
    else:
        center = supported_center(obs, mask, org, axes, support)
    if center is None or not np.isfinite(center).all():
        return None, "pregrasp:missing_object"
    center[2] = support
    initial = np.asarray(obs.proprioception["joint_position"])
    controller = JointLift(cal, names, initial)
    controller.commands, error = controller.path(PROFILES[shape], center)
    if error > 0.012:
        return None, "pregrasp:unreachable"
    return controller, None


def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def blend(a, b, t):
    return a + (b - a) * smooth(t)


kp = np.array([700.0, 700, 700, 220, 220, 180, 170, 60, 45, 45])
kd = np.array([45.0, 45, 45, 11, 11, 7, 7, 1.7, 1.3, 1.3])


class JointLift:
    def __init__(self, model, names, initial):
        self.model = model
        self.initial = self.prev = initial
        self.d = d = m.MjData(model)
        if (
            names != [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
            or len(names) != 43
        ):
            raise ValueError("Expected G1 Dex3 encoder layout")
        idx = np.r_[12:15, 29:36]
        joints = model.actuator_trnid[:, 0]
        qa = model.jnt_qposadr[joints]
        vd = model.jnt_dofadr[joints]
        ax = qa[idx]
        av = vd[idx]
        lo, hi = model.jnt_range[joints[idx]].T
        d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        w = model.body("right_wrist_yaw_link").id
        self.idx, self.qa, self.vd, self.ax, self.av = idx, qa, vd, ax, av
        self.lo, self.hi, self.w = lo, hi, w
        self.full = np.zeros((model.nv, model.nv))
        self.A = np.ix_(av, av)
        self.commands = None

    def solve(self, q, pos, rot):
        model, d, w, ax, av, lo, hi = (
            self.model,
            self.d,
            self.w,
            self.ax,
            self.av,
            self.lo,
            self.hi,
        )
        J = np.zeros((6, model.nv))
        for i in range(60):
            d.qpos[ax] = q
            m.mj_kinematics(model, d)
            m.mj_comPos(model, d)
            m.mj_jacBody(model, d, J[:3], J[3:], w)
            err = np.r_[
                pos - d.xpos[w],
                0.2 * (rot * R.from_matrix(d.xmat[w].reshape(3, 3)).inv()).as_rotvec(),
            ]
            if np.linalg.norm(err) < 0.0001:
                break
            J[3:] *= 0.2
            a = J[:, av]
            step = a.T @ np.linalg.solve(a @ a.T + 0.001 * np.eye(6), err)
            q = np.clip(q + np.clip(step, -0.16, 0.16), lo + 0.025, hi - 0.025)
        return q, np.linalg.norm(err)

    def gen(self, p, center):
        angle, pitch = p[3:5]
        rot = R.from_euler("ZYX", [angle, pitch, -np.pi / 2 + p[14]])
        pos = center + R.from_euler("z", angle).apply([-p[0], -p[1], p[2]])
        q = np.array([0.13, -0.04, 0, -0.75, -0.51, 0.68, 0.88, -0.75, 0.35, 0.08])
        q, e = self.solve(q, pos, rot)
        points = [q]
        errs = [e]
        for dz in np.linspace(0.01, 0.12, 12):
            q, e = self.solve(q, pos + [0, 0, dz], rot)
            points.append(q)
            errs.append(e)
        return np.array(points), max(errs)

    def path(self, p, center):
        initial, idx = self.initial, self.idx
        poses, e = self.gen(p, center)

        def at(t):
            l = min(11.999, max(0.0, t * 12))
            i = int(l)
            return poses[i] + (poses[i + 1] - poses[i]) * (l - i)

        start = initial[idx]
        mid = np.array([0.0, 0.0, 0.0, 0.85, -0.85, 0.0, 0.65, -0.15, 0.0, 0.0])
        prep = np.array([0.0, 0.0, 0.0, 0.35, -1.05, 0.0, -0.92, -0.35, 0.0, 0.0])
        f0 = np.array([p[15], *p[5:9], *p[7:9]])
        curved = abs(p[3]) > 0.85
        f1 = np.array(
            [p[15], *p[9:11], *(p[11:13] if curved else [1.25, 1.50]), *p[11:13]]
        )

        def goal(t):
            q = initial.copy()
            if t < 0.40:
                q[idx] = blend(start, mid, t / 0.4)
            elif t < 0.8:
                q[idx] = blend(mid, prep, (t - 0.4) / 0.4)
            elif t < 1.8:
                q[idx] = blend(prep, poses[-1], t - 0.8)
            else:
                q[idx] = at(
                    1 - smooth((t - 1.85) / 0.65) + 0.90 * smooth((t - 3.85) / 0.7)
                )
            q[-7:] = f0 * smooth(t / 1.3)
            if t >= 2.55:
                for sl, delay in [(slice(0, 3), p[13]), (slice(3, 7), 0.0)]:
                    f = min(
                        1.0, max(0.0, (t - 2.55 - delay) / (0.5 if curved else 0.65))
                    )
                    q[-7:][sl] = f0[sl] + (f1[sl] - f0[sl]) * (
                        smooth(f) if curved else f
                    )
            return q

        return np.array([goal(i * 0.005) for i in range(1150)]), e

    def torque(self, q, step):
        model, d, idx = self.model, self.d, self.idx
        goal = self.commands[step]
        v = (q - self.prev) / 0.005
        self.prev = q.copy()
        d.qpos[self.qa] = q
        d.qvel[self.vd] = v
        m.mj_fwdPosition(model, d)
        m.mj_fwdVelocity(model, d)
        m.mj_fullM(model, d, self.full)
        mat = self.full[self.A]
        torque = 35 * (goal - q) - 1.2 * v
        pd = kp * (goal[idx] - q[idx]) - kd * v[idx]
        torque[idx] = (
            mat @ np.linalg.solve(mat + np.diag(kd * 0.005), pd) + d.qfrc_bias[self.av]
        )
        return np.clip(torque, *model.actuator_ctrlrange.T)
