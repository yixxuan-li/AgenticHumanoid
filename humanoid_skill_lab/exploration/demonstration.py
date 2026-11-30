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
