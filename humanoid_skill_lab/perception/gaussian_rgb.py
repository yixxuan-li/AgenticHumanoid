"""Depth-test simulated foreground against registered reconstruction depth."""
import numpy as np


def composite_rgb(background_rgb, static_depth, foreground_rgb, foreground_depth,
                  foreground_mask, *, depth_tolerance_m=0.002):
    """Composite rectified buffers with optical-axis depth in meters."""
    shape = static_depth.shape
    if (static_depth.ndim != 2 or foreground_depth.shape != shape
            or foreground_mask.shape != shape or foreground_mask.dtype != np.bool_
            or background_rgb.shape != (*shape, 3)
            or foreground_rgb.shape != background_rgb.shape
            or background_rgb.dtype != np.uint8 or foreground_rgb.dtype != np.uint8):
        raise ValueError("Expected aligned uint8 RGB, metric depth, and boolean mask buffers")
    if not np.isfinite(depth_tolerance_m) or depth_tolerance_m < 0:
        raise ValueError("Depth tolerance must be nonnegative and finite")
    static_valid = np.isfinite(static_depth) & (static_depth > 0)
    foreground_valid = np.isfinite(foreground_depth) & (foreground_depth > 0)
    visible = foreground_mask & foreground_valid & (
        ~static_valid | (foreground_depth <= static_depth + depth_tolerance_m))
    rgb = background_rgb.copy()
    rgb[visible] = foreground_rgb[visible]
    depth = np.where(static_valid, static_depth, np.nan)
    depth[visible] = foreground_depth[visible]
    return rgb, depth
