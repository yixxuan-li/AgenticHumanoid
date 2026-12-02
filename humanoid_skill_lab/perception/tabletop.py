"""Localize a named tabletop object or placement region from a head RGB-D frame."""
from json import JSONDecodeError
from pathlib import Path

import numpy as np

from humanoid_skill_lab.exploration.gpt_client import GPTError
from humanoid_skill_lab.exploration.llm_worker import DEFAULT_LLM_CONFIG, invoke_worker


def estimate(
    depth,
    box,
    position,
    rotation,
    fovy,
    support_height,
    mask=None,
    *,
    min_height_offset=0.011,
    max_height_offset=0.090,
    depth_bias_m=0.0,
):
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
    valid = np.isfinite(ranges) & (ranges > 0.1) & (ranges < 2.0)
    if mask is not None:
        valid &= mask[rows, cols]
    focal = 0.5 * h / np.tan(np.deg2rad(fovy) / 2)
    rays = np.column_stack(
        (
            (cols[valid] + 0.5 - w / 2) / focal,
            (h / 2 - rows[valid] - 0.5) / focal,
            -np.ones(np.count_nonzero(valid)),
        )
    )
    points = (rays * ranges[valid, None]) @ rotation.reshape(3, 3).T + position
    points = points[
        (points[:, 2] > support_height + min_height_offset)
        & (points[:, 2] < support_height + max_height_offset)
    ]
    if len(points) < 8:
        return None
    center = np.median(points, axis=0)
    if depth_bias_m:
        view_xy = center[:2] - np.asarray(position, dtype=float)[:2]
        norm = float(np.linalg.norm(view_xy))
        if norm > 1e-6:
            center = center.copy()
            center[:2] += (view_xy / norm) * float(depth_bias_m)
    _, _, axes = np.linalg.svd(points[:, :2] - center[:2], full_matrices=False)
    yaw = float(np.arctan2(axes[0, 1], axes[0, 0]))
    return center, yaw


def build_grounding_prompt(name, *, target_kind="object", surface_name="desk"):
    if target_kind == "region":
        return (
            f"Locate the {name} placement region on the {surface_name} in this humanoid head-camera image. "
            "Ignore the robot's arms and hands in the foreground. "
            'Return ONLY valid JSON {"box": [x0, y0, x1, y1]} with integer coordinates normalized to 0..1000 '
            '(top-left x0,y0 to bottom-right x1,y1). Return {"box": null} if the region is absent or obscured.'
        )
    return (
        f"Locate the {name} on the {surface_name} in this humanoid head-camera image. "
        "Ignore the robot's arms, hands, and other objects on the desk. "
        'Return ONLY valid JSON {"box": [x0, y0, x1, y1]} with integer coordinates normalized to 0..1000 '
        '(top-left x0,y0 to bottom-right x1,y1). Return {"box": null} if the object is absent or obscured.'
    )


def _appearance_mask(rgb, color):
    if color is None:
        return None
    rgb = rgb.astype(float)
    brightness = rgb.max(axis=2, keepdims=True)
    chroma = rgb / np.maximum(brightness, 1.0)
    color = np.asarray(color, dtype=float)
    return (brightness[..., 0] > 28.0) & (np.linalg.norm(chroma - color / color.max(), axis=2) < 0.34)


def ground(
    image,
    rgb,
    depth,
    view,
    fovy,
    name,
    height,
    color,
    evidence,
    *,
    llm_config=None,
    bashrc=False,
    inherit_credentials=False,
    snapshot=None,
    target_kind="object",
    surface_name="desk",
    depth_bias_m=0.0,
):
    prompt = build_grounding_prompt(name, target_kind=target_kind, surface_name=surface_name)
    image = Path(image).resolve()
    try:
        if snapshot is not None:
            from humanoid_skill_lab.exploration.local_vision import predict

            response = predict(snapshot, prompt, {}, [image], evidence)
        else:
            config = llm_config or DEFAULT_LLM_CONFIG
            payload = {
                "prompt": prompt,
                "image_paths": [str(image)],
                "image_detail": "high",
                "target": name,
                "target_kind": target_kind,
                "surface": surface_name,
            }
            response = invoke_worker(
                "perceive",
                payload,
                config,
                evidence,
                bashrc=bashrc,
                inherit_credentials=inherit_credentials,
            )
    except (JSONDecodeError, GPTError):
        return None
    if not isinstance(response, dict):
        return None
    mask = _appearance_mask(rgb, color)
    if target_kind == "region":
        return estimate(
            depth,
            response.get("box"),
            view.xpos,
            view.xmat,
            fovy,
            height,
            mask,
            min_height_offset=-0.015,
            max_height_offset=0.045,
        )
    return estimate(
        depth,
        response.get("box"),
        view.xpos,
        view.xmat,
        fovy,
        height,
        mask,
        depth_bias_m=depth_bias_m,
    )
