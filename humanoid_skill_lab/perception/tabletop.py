"""Localize a named tabletop object from a head RGB-D frame."""
import numpy as np


def estimate(depth, box, position, rotation, fovy, support_height, mask=None):
    if not isinstance(box, list) or len(box) != 4:
        return None
    try:
        box = np.asarray(box, dtype=float)
    except (ValueError, TypeError):
        return None
    if not np.isfinite(box).all() or np.any((box < 0) | (box > 1000)):
        return None
    h, w = depth.shape
    x0, y0, x1, y1 = np.rint(box * [w, h, w, h] / 1000).astype(int)
    if x1 <= x0 or y1 <= y0:
        return None
    rows, cols = np.mgrid[y0:y1, x0:x1]
    ranges = depth[rows, cols]
    valid = np.isfinite(ranges) & (ranges > .1) & (ranges < 2)
    if mask is not None:
        valid &= mask[rows, cols]
    focal = .5*h / np.tan(np.deg2rad(fovy)/2)
    rays = np.column_stack(((cols[valid]+.5-w/2)/focal, (h/2-rows[valid]-.5)/focal,
                            -np.ones(np.count_nonzero(valid))))
    points = (rays*ranges[valid, None]) @ rotation.reshape(3, 3).T + position
    points = points[(points[:, 2] > support_height+.011) & (points[:, 2] < support_height+.090)]
    if len(points) < 8:
        return None
    center = np.median(points, axis=0)
    _, _, axes = np.linalg.svd(points[:, :2]-center[:2], full_matrices=False)
    yaw = float(np.arctan2(axes[0, 1], axes[0, 0]))
    return center, yaw


def ground(snapshot, image, rgb, depth, view, fovy, name, height, color, evidence):
    from json import JSONDecodeError
    from humanoid_skill_lab.exploration.local_vision import predict

    try:
        response = predict(snapshot,
                           f'Locate the {name} on the desk in this head-camera image. '
                           'Return only JSON {"box":[x0,y0,x1,y1]} with coordinates normalized '
                           'to 0..1000. Return {"box":null} if the object is absent or obscured.',
                           {}, [image], evidence)
    except JSONDecodeError:
        return None
    if not isinstance(response, dict):
        return None
    # Use the asset's natural appearance to refine the language model's box.
    # Reject broad detections when the named foreground appearance is absent.
    rgb = rgb.astype(float)
    brightness = rgb.max(axis=2, keepdims=True)
    chroma = rgb / np.maximum(brightness, 1.)
    color = np.asarray(color)
    mask = (brightness[..., 0] > 38) & (np.linalg.norm(chroma-color/color.max(), axis=2) < .30)
    return estimate(depth, response.get("box"), view.xpos, view.xmat, fovy, height, mask)
