"""Select one raised, color-matched component from a fresh head frame."""
import cv2
import numpy as np

from humanoid_skill_lab.perception.state_estimator import validate_onboard_observation


# OpenCV HSV hue is half the angle in degrees. Red wraps at 180.
HUES = {"red": (170, 10), "orange": (10, 19), "yellow": (19, 36),
        "green": (36, 86), "blue": (94, 131)}


def color_band(obs, color):
    hue, sat, value = cv2.split(cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2HSV))
    low, high = HUES[color]
    band = (hue >= low) & (hue < high) if low < high else (hue >= low) | (hue < high)
    return band & (sat > 150) & (value > 60)


def color_target(obs, color, *, surface=True):
    validate_onboard_observation(obs)
    mask = np.zeros(obs.rgb.shape[:2], bool)
    if not obs.has_calibrated_depth():
        return mask
    depth = obs.depth
    valid = np.isfinite(depth) & (depth > .05) & (depth < 1.2)
    foreground = color_band(obs, color) & valid
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8))
    matches = []
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < 40:
            continue
        region = labels == i
        if surface:
            # A hand crossing the background can corrupt a support fit.
            # Test curvature on the component itself before using its ring.
            y, x = np.nonzero(region)
            design = np.column_stack((x, y, np.ones_like(x)))
            fit = np.linalg.lstsq(design, 1 / depth[region], rcond=None)[0]
            error = np.abs(1 / np.maximum(.1, design @ fit) - depth[region])
            if np.quantile(error, .75) > .003:
                matches.append(region)
                continue
        # Reject markings that lie on the surrounding plane. Inverse depth
        # on a planar surface is affine in pixel coordinates.
        ring = cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        ring &= valid & ~region
        y, x = np.nonzero(ring)
        if len(x) < 20:
            continue
        a = np.column_stack((x, y, np.ones_like(x)))
        inv = 1 / depth[ring]
        keep = np.ones(len(x), bool)
        for _ in range(3):
            fit = np.linalg.lstsq(a[keep], inv[keep], rcond=None)[0]
            residual = np.abs(a @ fit - inv)
            keep = residual <= np.quantile(residual, .65)
        y, x = np.nonzero(region)
        gap = 1 / np.maximum(.1, fit[0] * x + fit[1] * y + fit[2]) - depth[region]
        if np.median(gap) > .012:
            matches.append(region)
    return matches[0] if len(matches) == 1 else mask


def raised_target(obs, color, origin, axes):
    """Filter horizontal markings with the measured height of the local table."""
    validate_onboard_observation(obs)
    empty = np.zeros(obs.rgb.shape[:2], bool)
    if not obs.has_calibrated_depth():
        return empty
    valid = np.isfinite(obs.depth) & (obs.depth > .05) & (obs.depth < 1.2)
    y, x = np.nonzero(valid)
    k = obs.intrinsics
    d = obs.depth[valid]
    xyz = np.column_stack(((x - k[0, 2]) * d / k[0, 0], (y - k[1, 2]) * d / k[1, 1], d)) @ axes.T + origin
    pixels = np.full((*valid.shape, 3), np.nan)
    pixels[valid] = xyz
    count, labels, stats, _ = cv2.connectedComponentsWithStats((valid & color_band(obs, color)).astype(np.uint8))
    matches = []
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < 40:
            continue
        region = labels == i
        center = np.median(pixels[region], axis=0)
        distance = np.linalg.norm(xyz[:, :2] - center[:2], axis=1)
        ring = xyz[(distance > .075) & (distance < .20), 2]
        counts, bins = np.histogram(ring, bins=200, range=(-.50, .50))
        peak = counts.argmax()
        if counts[peak] < 80:
            continue
        plane = np.median(ring[np.abs(ring - bins[peak]) < .008])
        raised = region & (pixels[:, :, 2] > plane + .009) & (pixels[:, :, 2] < plane + .14)
        if raised.sum() >= 40:
            matches.append(raised)
    return matches[0] if len(matches) == 1 else empty


def supported_center(obs, mask, origin, axes, support):
    """Center a pinch on the upper section of a non-spherical depth cluster."""
    k = obs.intrinsics
    y, x = np.nonzero(mask)
    d = obs.depth[mask]
    cloud = np.column_stack(((x - k[0, 2]) * d / k[0, 0], (y - k[1, 2]) * d / k[1, 1], d)) @ axes.T + origin
    cloud = cloud[(cloud[:, 2] > support + .006) & (cloud[:, 2] < support + .14)]
    if len(cloud) < 35:
        return None
    height = np.quantile(cloud[:, 2], .96) - support
    top = cloud[cloud[:, 2] >= support + height - .012]
    if len(top) < 12 or height < .018:
        return None
    low, high = np.quantile(top[:, :2], [.05, .95], axis=0)
    if max(high - low) > .20 or min(high - low) < .012:
        return None
    return np.r_[(low + high) / 2, support + height * .5]
