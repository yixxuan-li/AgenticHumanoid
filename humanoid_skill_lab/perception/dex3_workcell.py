"""RGB-D localization of a red block and cyan destination in a Dex3 workcell."""
import numpy as np
from scipy.ndimage import label


def locate_marker(rgb, depth, position, rotation, fovy, marker, *, workcell=None,
                  full_pad=False, resting_cube=False, workpiece_size=None):
    """Return the median world point on the highest visible marker surface."""
    if (full_pad or resting_cube) and workcell is None:
        raise ValueError("A surface fit requires a workcell frame")
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    if marker == "block":
        color = (red > 115) & (red > 1.7 * green) & (red > 1.7 * blue)
    elif marker == "destination":
        color = (green > 110) & (blue > 110) & (red < .45 * np.minimum(green, blue))
    elif marker == "blue_block":
        color = (blue > 125) & (blue > 2.3 * np.maximum(red, green))
    elif marker == "yellow_destination":
        color = (red > 150) & (green > .65 * red) & (blue < .3 * green)
    else:
        raise ValueError(f"Unknown marker {marker}")
    components, _ = label(color & np.isfinite(depth) & (depth > .15) & (depth < 1.5))
    counts = np.bincount(components.ravel())
    counts[0] = 0
    height, width = depth.shape
    focal = .5 * height / np.tan(np.deg2rad(fovy) / 2)
    for component in np.argsort(-counts):
        if counts[component] < 5:
            break
        rows, cols = np.nonzero(components == component)
        points = np.column_stack(((cols + .5 - width / 2) / focal,
                                  (height / 2 - rows - .5) / focal,
                                  -np.ones(len(rows))))
        points *= depth[rows, cols, None]
        world = points @ rotation.reshape(3, 3).T + position
        if workcell is not None:
            origin, orientation = workcell
            local = orientation.inv().apply(world - origin)
            world = world[(np.abs(local[:, 0]) < .34) & (local[:, 1] > .35)
                          & (local[:, 1] < .98) & (local[:, 2] >= .685) & (local[:, 2] < 1.16)]
        if len(world) >= 5:
            highest = world[:, 2] >= np.quantile(world[:, 2], .75) - .004
            surface = world[highest]
            if resting_cube:
                # The authored tabletop and 5 cm workpiece specify a resting
                # top height. Reject RGB pixels whose mesh depths hit occluders.
                top_height = origin[2] + (.74 if workpiece_size is None else .69 + workpiece_size[2])
                surface = world[np.abs(world[:, 2] - top_height) < .010]
                if len(surface) < 9:
                    continue
                local = orientation.inv().apply(surface - origin)
                lower, upper = np.quantile(local, [.02, .98], axis=0)
                extent = (upper - lower)[:2]
                minimum, maximum = (.030, .066) if workpiece_size is None else (
                    .60 * np.asarray(workpiece_size[:2]), 1.32 * np.asarray(workpiece_size[:2]))
                if np.any(extent < minimum) or np.any(extent > maximum):
                    continue
                center = (lower + upper) / 2
                center[2] = np.median(local[:, 2])
                return origin + orientation.apply(center)
            if full_pad:
                local = orientation.inv().apply(surface - origin)
                lower, upper = np.quantile(local, [.01, .99], axis=0)
                if np.any((upper - lower)[:2] < .104):
                    continue
                return origin + orientation.apply((lower + upper) / 2)
            return np.median(surface, axis=0)
    return None
