"""Full-frame Astra grounding. All coordinates refer to this observation only."""

import json
from itertools import count

import cv2
import numpy as np

from humanoid_skill_lab.exploration.llm_worker import GPTError, invoke_worker

from .state_estimator import validate_onboard_observation

MODEL = "gpt-6.3-astra"
CONFIG = {
    "model": MODEL,
    "base_url": "https://api.openai.com/v1",
    "allow_env_endpoint_override": False,
    "timeout_seconds": 60,
    "retries": 0,
    "max_output_tokens": 1800,
}
GROUND = """Ground the requested entity directly in the entire current robot head RGB.
Return a JSON object with visibility (visible, missing, ambiguous or occluded),
box [left,top,right,bottom], points (1-4 foreground [x,y] points well inside
the visible entity), shape (sphere, cylinder, box, irregular, surface or container),
and attributes (short semantic description string). Coordinates are integers
normalized to 0..1000 with origin top left. Use a tight box. Exclude hands,
reflections and background. For an open container include its inside floor.
For a support choose an unobstructed usable patch. When identity is uncertain
or the target cannot be seen, use null box and empty points."""


def write_astra_config(path):
    path.write_text(json.dumps(CONFIG, indent=2) + "\n")


def request(config, output, prompt, context, obs=None, *, bashrc=False, mode="perceive"):
    if json.loads(config.read_text()) != CONFIG:
        raise GPTError("Astra configuration differs from frozen configuration")
    payload = dict(context, prompt=prompt, image_paths=[])
    if obs is not None:
        validate_onboard_observation(obs)
        output.parent.mkdir(parents=True, exist_ok=True)
        image = output.with_suffix(".png")
        if not cv2.imwrite(str(image), cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2BGR)):
            raise OSError("Cannot save head RGB")
        payload["image_paths"].append(str(image.resolve()))
    return invoke_worker(
        mode, payload, config, output, bashrc=bashrc, inherit_credentials=not bashrc, timeout=85
    )


def preflight(config, output, bashrc=False):
    answer = request(
        config, output, 'Return exactly the JSON object {"ready": true}.', {}, bashrc=bashrc, mode="plan"
    )
    if answer != {"ready": True}:
        raise GPTError("Astra structured completion check failed")


def segment(obs, answer):
    validate_onboard_observation(obs)
    mask = np.zeros(obs.rgb.shape[:2], bool)
    if not isinstance(answer, dict) or answer.get("visibility") not in (
        "visible",
        "missing",
        "ambiguous",
        "occluded",
    ):
        raise GPTError("Invalid visibility")
    if answer["visibility"] != "visible":
        return mask
    box, points = answer.get("box"), answer.get("points")
    if not (
        isinstance(box, list)
        and len(box) == 4
        and isinstance(points, list)
        and 1 <= len(points) <= 4
        and all(isinstance(p, list) and len(p) == 2 for p in points)
        and all(type(i) is int and 0 <= i <= 1000 for i in box + [i for p in points for i in p])
        and answer.get("shape") in ("sphere", "box", "cylinder", "irregular", "surface", "container")
        and isinstance(answer.get("attributes"), str)
    ):
        raise GPTError("Invalid grounding fields")
    x0, y0, x1, y1 = box
    if not all(x0 < x < x1 and y0 < y < y1 for x, y in points):
        raise GPTError("Foreground outside grounding box")
    if not obs.has_calibrated_depth():
        return mask
    h, w = mask.shape
    scale = np.array([w - 1, h - 1]) / 1000
    x0, y0, x1, y1 = np.rint(np.tile(scale, 2) * box).astype(int)
    depth = obs.depth[y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
    # Floating-range flood fill follows sloping surfaces but stops at depth jumps.
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 4)
    depth[~valid] = -10
    for x, y in np.rint(scale * points).astype(int):
        if not valid[y - y0, x - x0]:
            continue
        region = np.zeros(np.add(depth.shape, 2), np.uint8)
        cv2.floodFill(depth, region, (int(x - x0), int(y - y0)), 0, 0.012, 0.012, cv2.FLOODFILL_MASK_ONLY | 4)
        mask[y0 : y1 + 1, x0 : x1 + 1] |= region[1:-1, 1:-1].astype(bool)
    return mask


class AstraObjectDetector:
    def __init__(self, target_description, config, output, *, bashrc=False):
        self.target_description = target_description
        self.config = config
        self.output = output
        self.bashrc = bashrc
        self.requests = count()

    def __call__(self, observation):
        answer = request(
            self.config,
            self.output / f"detection_{next(self.requests):04d}",
            GROUND,
            {"target": self.target_description},
            observation,
            bashrc=self.bashrc,
        )
        return segment(observation, answer)
