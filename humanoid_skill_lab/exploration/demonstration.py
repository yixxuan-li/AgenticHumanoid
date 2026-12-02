"""Extract advisory frames from a synthetic demonstration."""
from pathlib import Path

from humanoid_skill_lab.provenance import digest


def prepare_synthetic_demonstration(source, output):
    import cv2
    from PIL import Image

    source, output = Path(source), Path(output)
    output.mkdir(exist_ok=True)
    images = []
    if source.suffix.lower() in {".mp4", ".mov", ".webm"}:
        video = cv2.VideoCapture(str(source))
        try:
            count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            if count < 2:
                raise ValueError("Synthetic demonstration video needs at least two decodable frames")
            for index in (0, count - 1):
                video.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = video.read()
                if not ok:
                    raise ValueError(f"Cannot decode demonstration frame {index}")
                images.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        finally:
            video.release()
    else:
        with Image.open(source) as image:
            images.append(image.convert("RGB"))
    paths = []
    for i, image in enumerate(images):
        image.thumbnail((1280, 720))
        dest = output / f"hint_{i:02d}.jpg"
        image.save(dest, quality=90)
        paths.append(str(dest.resolve()))
    return {"kind": "synthetic_human_demonstration", "source_sha256": digest(source),
            "usage": "advisory_only", "image_paths": paths}


def load_demonstration_manifest(path):
    """Load a provider's advisory frames with integrity and scene provenance."""
    import json

    path = Path(path)
    manifest = json.loads(path.read_text())
    if manifest.get("kind") not in {"retrieved_video", "generated_keyframes", "generated_video"}:
        raise ValueError("Unknown demonstration kind")
    for key in ("task", "scene", "source"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise ValueError(f"Demonstration requires {key}")
    frames = manifest.get("frames")
    if not isinstance(frames, list) or not 1 <= len(frames) <= 3:
        raise ValueError("Expected one to three demonstration frames")
    paths = []
    for frame in frames:
        image = (path.parent / frame["path"]).resolve()
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError("Expected a JPEG or PNG demonstration frame")
        if digest(image) != frame["sha256"]:
            raise ValueError("Demonstration frame digest mismatch")
        paths.append(str(image))
    return {**manifest, "usage": "advisory_only", "image_paths": paths}


def write_demonstration_manifest(output, *, kind, task, scene, source, frames, provenance):
    """Package selected frames returned by a retrieval or generation provider."""
    import json
    from PIL import Image

    frames = tuple(frames)
    if not 1 <= len(frames) <= 3:
        raise ValueError("Expected one to three demonstration frames")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    selected = []
    for index, frame in enumerate(frames):
        destination = output / f"frame_{index:02d}.jpg"
        with Image.open(frame) as image:
            rgb = image.convert("RGB")
            rgb.thumbnail((1280, 720))
            rgb.save(destination, quality=90)
        selected.append({"path": destination.name, "sha256": digest(destination)})
    path = output / "demonstration.json"
    manifest = {"kind": kind, "task": task, "scene": scene, "source": source,
                "frames": selected, "provenance": provenance}
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    load_demonstration_manifest(path)
    return path
