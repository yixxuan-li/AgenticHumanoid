"""Online advisory demonstration providers for the exploration proposal step."""
import base64
from contextlib import closing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from .demonstration import write_demonstration_manifest
from humanoid_skill_lab.provenance import digest


def retrieve_video(config, output):
    """Search public dataset cards and sample a pinned repository preview."""
    import imageio_ffmpeg
    import httpx
    from PIL import Image

    host = "https://huggingface.co"
    with httpx.Client(timeout=45, follow_redirects=True) as http:
        result = http.get(f"{host}/api/datasets", params={"search": config["query"], "limit": 12})
        result.raise_for_status()
        for dataset in result.json():
            if dataset.get("private") or dataset.get("gated") or dataset.get("disabled"):
                continue
            if not all(word.casefold() in dataset.get("description", "").casefold()
                       for word in config["description_terms"]):
                continue
            identifier = quote(dataset["id"], safe="/")
            revision = dataset["sha"]
            tree = http.get(f"{host}/api/datasets/{identifier}/tree/{revision}")
            tree.raise_for_status()
            video = next((item for item in tree.json()
                          if item["path"].lower().endswith(".mp4")
                          and 0 < item.get("size", 0) <= 32_000_000), None)
            if video is None:
                continue
            url = f"{host}/datasets/{identifier}/resolve/{revision}/{quote(video['path'])}"
            with TemporaryDirectory() as cache:
                cache = Path(cache)
                source = cache / "preview.mp4"
                with http.stream("GET", url) as download, source.open("wb") as target:
                    download.raise_for_status()
                    size = 0
                    for chunk in download.iter_bytes():
                        size += len(chunk)
                        if size > 32_000_000:
                            raise ValueError("Demonstration exceeded the 32 MB download limit")
                        target.write(chunk)
                count, _ = imageio_ffmpeg.count_frames_and_secs(str(source))
                indices = [int(count * fraction) for fraction in (.15, .5, .82)]
                frames = []
                with closing(imageio_ffmpeg.read_frames(str(source))) as decoder:
                    metadata = next(decoder)
                    for index, pixels in enumerate(decoder):
                        if index in indices:
                            image = cache / f"frame_{index}.jpg"
                            Image.frombytes("RGB", metadata["size"], pixels).save(image)
                            frames.append(image)
                        if index >= indices[-1]:
                            break
                if len(frames) == 3 and len(set(indices)) == 3:
                    return write_demonstration_manifest(
                        output, kind="retrieved_video", task=config["task"], scene=config["scene"],
                        source=url, frames=frames,
                        provenance={"dataset": dataset["id"], "revision": revision,
                                    "source_sha256": digest(source), "query": config["query"],
                                    "frame_indices": indices})
    raise ValueError("The dataset search returned no matching decodable public preview")


def generate_keyframe(config, output):
    """Generate one advisory frame using a calibrated workcell view as input."""
    import httpx

    key = os.environ.get(config.get("key_env", "DASHSCOPE_API_KEY"))
    if not key:
        raise ValueError("The configured image provider credential is missing")
    reference = Path(config["reference_image"])
    image_type = "png" if reference.suffix.lower() == ".png" else "jpeg"
    image = f"data:image/{image_type};base64," + base64.b64encode(reference.read_bytes()).decode()
    model = "wan2.6-image"
    prompt = (f"Depict a single realistic manipulation keyframe. Task: {config['task']}. "
              f"Scene: {config['scene']}. {config['keyframe_description']} "
              "Preserve the surface, background and fixed objects in the reference image. "
              "Keep the block and destination distinct. No text, annotations or arrows.")
    body = {"model": model, "input": {"messages": [{"role": "user", "content": [
        {"image": image}, {"text": prompt}]}]},
        "parameters": {"n": 1, "size": "1280*720", "enable_interleave": False, "watermark": True}}
    endpoint = config.get("endpoint", "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation")
    with httpx.Client(timeout=125, follow_redirects=True, trust_env=False) as http:
        response = http.post(endpoint, headers={"Authorization": f"Bearer {key}"}, json=body)
        if not response.is_success:
            raise RuntimeError(f"Image provider returned HTTP {response.status_code}")
        result = response.json()
        url = next(part["image"] for part in result["output"]["choices"][0]["message"]["content"]
                   if "image" in part)
        with TemporaryDirectory() as cache:
            frame = Path(cache) / "generated.png"
            generated = http.get(url, timeout=30)
            generated.raise_for_status()
            frame.write_bytes(generated.content)
            return write_demonstration_manifest(
                output, kind="generated_keyframes", task=config["task"], scene=config["scene"],
                source=model, frames=[frame], provenance={"request_id": result.get("request_id"),
                "reference_sha256": digest(reference), "prompt": prompt,
                "output_sha256": digest(frame)})
