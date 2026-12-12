"""Metric estimates from one aligned head RGB-D frame, in the pelvis frame."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


class Uncertain(Exception):
    """A fresh observation or different strategy is needed before advancing."""


@dataclass(frozen=True)
class Geometry:
    center: np.ndarray
    dimensions: np.ndarray
    axes: np.ndarray
    normal: np.ndarray
    uncertainty: float
    visibility: float
    shape: str


def pointmap(obs, origin, rotation):
    if not obs.has_calibrated_depth():
        raise Uncertain("depth_unavailable")
    y, x = np.indices(obs.depth.shape)
    rays = np.stack([x, y, np.ones_like(x)], axis=-1) @ np.linalg.inv(obs.intrinsics).T
    with np.errstate(invalid="ignore"):
        return origin + (rays @ rotation.T) * obs.depth[..., None]


def estimate(points, mask, shape, origin):
    cloud = points[mask]
    if len(cloud) < 15 or not np.isfinite(cloud).all():
        raise Uncertain("insufficient_depth")
    center = np.median(cloud, axis=0)
    _, _, axes = np.linalg.svd(cloud - center, full_matrices=False)
    axes[-1] *= np.linalg.det(axes)
    local = (cloud - center) @ axes.T
    low, high = np.quantile(local, [0.02, 0.98], axis=0)
    dimensions = high - low
    center += ((low + high) / 2) @ axes
    normal = axes[-1].copy()
    if normal @ (origin - center) < 0:
        normal *= -1
    # Infer the unseen back only for rotationally symmetric shapes.
    if shape == "sphere":
        a = cloud - center
        offset = np.linalg.lstsq(2 * a, (a * a).sum(axis=1) - (a * a).sum(axis=1).mean(), rcond=None)[0]
        radius = np.median(np.linalg.norm(a - offset, axis=1))
        if 0.4 * dimensions[0] <= radius <= 0.85 * dimensions[0]:
            center += offset
            dimensions[:] = 2 * radius
    elif shape == "cylinder":
        center -= normal * max(0.0, dimensions[1] - dimensions[2]) / 2
        dimensions[2] = dimensions[1]
    y, x = np.nonzero(mask)
    coverage = len(cloud) / ((np.ptp(y) + 1) * (np.ptp(x) + 1))
    noise = np.median(cKDTree(cloud).query(cloud, k=2)[0][:, 1])
    uncertainty = float(noise + (1 - coverage) * dimensions[0] / 4)
    return Geometry(center, dimensions, axes, normal, uncertainty, float(coverage), shape)


def candidates(obj, obstacles, wrists, pad_offset, *, lowering=0.0):
    """Rank poses by span, distance to shoulders, swept wrist clearance and visibility."""
    tree = cKDTree(obstacles)
    major = obj.axes[0]
    yaw = np.arctan2(major[1], major[0])
    if np.cos(yaw) < 0:
        yaw += np.pi
    options = []
    for kind, angle, pitch, span in (
        ("side", -0.28, 0.10, 0.11),
        ("top", yaw, 1.15, 0.105),
        ("pinch", yaw, 0.45, 0.08),
        ("enveloping", 0.0, 0.25, 0.12),
        ("bimanual", 0.0, 0.15, 0.48),
    ):
        hands = ("right", "left") if kind == "bimanual" else ("right",)
        poses = {}
        drop = 0.0
        margins = []
        width = float(np.abs(obj.axes[:, 1]) @ obj.dimensions) if len(hands) == 2 else obj.dimensions[1]
        for hand in hands:
            sign = 1 if hand == "left" else -1
            rotation = Rotation.from_euler(
                "ZYX", [angle - sign * (0.55 if len(hands) == 2 else 0), pitch, sign * np.pi / 2]
            )
            contact = obj.center.copy()
            if len(hands) == 2:
                contact[1] += sign * width / 2
            wrist = contact - rotation.apply(pad_offset[hand])
            delta = wrist - [0.0, sign * 0.18, 0.25]
            # Bound the reachable workspace by current leg extension. The closing
            # stage must pass again with no credit for an unexecuted squat.
            vertical_span = np.sqrt(max(0.0, 0.62**2 - delta[:2] @ delta[:2]))
            drop = max(drop, min(lowering, max(0.0, -delta[2] - vertical_span)))
            reach = 0.64 - np.linalg.norm(delta + [0.0, 0.0, drop])
            path = np.linspace(wrists[hand], wrist, 24)
            clearance = min(0.15, tree.query(path)[0].min()) - 0.035
            margins.extend([reach, clearance])
            poses[hand] = (wrist, rotation.as_quat(scalar_first=True))
        margin = min(margins)
        score = (
            margin
            + 0.05 * obj.visibility
            - abs(width - 0.75 * span)
            - obj.uncertainty
            + 0.02 * abs(obj.normal @ rotation.apply([1.0, 0.0, 0.0]))
        )
        # Avoid extreme wrist rotation for isotropic objects with unstable PCA yaw.
        if obj.shape == "sphere" and kind == "side":
            score += 0.07
        options.append(
            {
                "kind": kind,
                "poses": poses,
                "score": float(score),
                "lowering_m": float(drop),
                "clearance_m": float(margin),
                "feasible": bool(margin > 0 and 0.008 < width <= span),
            }
        )
    return sorted(options, key=lambda c: -c["score"])


def placement(obj, destination, points, mask, relation):
    """Require support around the payload footprint and headroom over it."""
    radius = max(obj.dimensions[:2]) / 2 + 0.005
    height = max(0.01, np.abs(obj.axes[:, 2]) @ obj.dimensions / 2)
    patch = points[mask]
    if relation == "beside":
        dist = np.linalg.norm(points[..., :2] - destination.center[:2], axis=-1)
        patch = points[
            (dist < 0.30)
            & (dist > radius + destination.dimensions[0] / 2)
            & (points[..., 2] < destination.center[2])
        ]
    if len(patch) < 15:
        raise Uncertain("missing_support")
    z = np.median(patch[:, 2])
    support = patch[abs(patch[:, 2] - z) < 0.009, :2]
    if len(support) < 15:
        raise Uncertain("nonplanar_support")
    tree = cKDTree(support)
    angles = np.arange(16) * np.pi / 8
    ring = radius * np.column_stack((np.cos(angles), np.sin(angles)))
    above = points[(points[..., 2] > z + 0.012) & (points[..., 2] < z + 2 * height + 0.035)]
    obstacle_tree = cKDTree(above[:, :2])
    samples = support[:: max(1, len(support) // 500)]
    valid = tree.query(samples[:, None] + ring)[0].max(axis=1) < 0.012
    valid &= obstacle_tree.query(samples)[0] > radius
    if relation == "inside":
        low, high = np.quantile(points[mask, :2], [0.02, 0.98], axis=0)
        valid &= ((samples > low + radius) & (samples < high - radius)).all(axis=1)
    if not valid.any():
        raise Uncertain("no_feasible_placement")
    preferred = destination.center[:2] if relation != "on" else np.median(support, axis=0)
    best = min(samples[valid], key=lambda xy: np.linalg.norm(xy - preferred))
    return np.r_[best, z + height]


def corridor(points, up, height, payload_radius, offset):
    """Screen entire short swept footprints including both manipulation endpoints."""
    level = Rotation.align_vectors([0.0, 0.0, 1.0], up)[0]
    cloud = level.apply(points)
    cloud[:, 2] += height
    ground = cKDTree(cloud[abs(cloud[:, 2]) < 0.04, :2])
    obstacles = cKDTree(cloud[(cloud[:, 2] > 0.05) & (cloud[:, 2] < 1.75), :2])
    for angle in (0.0, -0.3, 0.3, -0.55, 0.55):
        forward = np.array([np.cos(angle), np.sin(angle)])
        lateral = np.array([-forward[1], forward[0]])
        route = np.linspace(0.0, 0.30, 9)[:, None] * forward
        for centers, radius in ((route, 0.29), (route + offset, payload_radius + 0.05)):
            tiles = centers[:, None] + np.linspace(-radius, radius, 7)[:, None] * lateral
            visible = tiles[tiles[..., 0] >= 0.18]
            if (
                not len(visible)
                or ground.query(visible)[0].max() > 0.09
                or obstacles.query(centers)[0].min() < radius
            ):
                break
        else:
            return route[-1]
    raise Uncertain("no_feasible_corridor")
