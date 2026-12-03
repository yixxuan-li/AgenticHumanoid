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
    with httpx.Client(timeout=125, follow_redirects=True, trust_env=config.get("trust_env", False)) as http:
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


def generate_human_demo_video(config, output):
    """Generate a task-conditioned human demonstration video via DashScope Wan I2V and sample 3 keyframes."""
    from contextlib import closing
    import time
    import httpx
    import imageio_ffmpeg
    from PIL import Image

    key = os.environ.get(config.get("key_env", "DASHSCOPE_API_KEY"))
    if not key:
        raise ValueError("The configured video provider credential is missing")
    reference = Path(config["reference_image"])
    image_type = "png" if reference.suffix.lower() == ".png" else "jpeg"
    img_url = f"data:image/{image_type};base64," + base64.b64encode(reference.read_bytes()).decode()
    model = config.get("model", "wan2.6-i2v")
    prompt = config.get("prompt") or (
        f"First-person realistic human hand demonstration completing the task: {config['task']}. "
        f"Scene: {config['scene']}. "
        "A human hand smoothly reaches from the bottom-right, securely grasps the target object around its center of mass, "
        "lifts it clearly above the surface, carries it steadily over the destination tray, and releases it gently so it rests stably. "
        "Keep the desk, lighting, and other objects unchanged. No text, overlays, or arrows."
    )
    submit_url = config.get(
        "endpoint",
        "https://dashscope.aliyuncs.com/api/v1/services/aigc/video-generation/video-synthesis",
    )
    headers = {"Authorization": f"Bearer {key}", "X-DashScope-Async": "enable", "Content-Type": "application/json"}
    body = {
        "model": model,
        "input": {"prompt": prompt, "img_url": img_url},
        "parameters": {
            "resolution": config.get("resolution", "720P"),
            "duration": int(config.get("duration", 5)),
            "prompt_extend": False,
        },
    }
    poll_timeout = float(config.get("poll_timeout_seconds", 300.0))
    with httpx.Client(timeout=60, follow_redirects=True, trust_env=config.get("trust_env", False)) as http:
        submit = http.post(submit_url, headers=headers, json=body)
        if not submit.is_success:
            raise RuntimeError(f"Video provider submit returned HTTP {submit.status_code}")
        task_id = submit.json().get("output", {}).get("task_id")
        if not task_id:
            raise RuntimeError("Video provider response missing task_id")
        poll_url = f"https://dashscope.aliyuncs.com/api/v1/tasks/{task_id}"
        deadline = time.monotonic() + poll_timeout
        video_url = None
        while time.monotonic() < deadline:
            time.sleep(5.0)
            status_resp = http.get(poll_url, headers={"Authorization": f"Bearer {key}"})
            if not status_resp.is_success:
                continue
            payload = status_resp.json().get("output", {})
            state = payload.get("task_status")
            if state == "SUCCEEDED":
                video_url = payload.get("video_url")
                break
            if state in {"FAILED", "CANCELED"}:
                raise RuntimeError(f"Video generation task {state}: {payload.get('message', '')}")
        if not video_url:
            raise TimeoutError("Video generation timed out before SUCCEEDED")
        with TemporaryDirectory() as cache:
            cache = Path(cache)
            mp4 = cache / "human_demo.mp4"
            with http.stream("GET", video_url) as stream, mp4.open("wb") as target:
                stream.raise_for_status()
                for chunk in stream.iter_bytes():
                    target.write(chunk)
            count, _ = imageio_ffmpeg.count_frames_and_secs(str(mp4))
            if count < 3:
                raise ValueError("Generated demonstration video has fewer than 3 frames")
            indices = [int(count * f) for f in (0.15, 0.50, 0.85)]
            frames = []
            with closing(imageio_ffmpeg.read_frames(str(mp4))) as decoder:
                meta = next(decoder)
                for index, pixels in enumerate(decoder):
                    if index in indices:
                        frame_path = cache / f"frame_{index}.jpg"
                        Image.frombytes("RGB", meta["size"], pixels).save(frame_path)
                        frames.append(frame_path)
                    if index >= indices[-1]:
                        break
            if len(frames) != 3:
                raise ValueError("Could not decode 3 keyframes from generated demonstration video")
            output_dir = Path(output)
            manifest_path = write_demonstration_manifest(
                output_dir,
                kind="generated_video",
                task=config["task"],
                scene=config["scene"],
                source=model,
                frames=frames,
                provenance={
                    "task_id": task_id,
                    "reference_sha256": digest(reference),
                    "prompt": prompt,
                    "video_sha256": digest(mp4),
                    "frame_indices": indices,
                },
            )
            saved_mp4 = output_dir / "human_demo.mp4"
            saved_mp4.write_bytes(mp4.read_bytes())
            return manifest_path


def retrieve_local_demonstration(task_text, library_roots, output):
    """Retrieve the closest verified local human/robot demonstration manifest by token overlap."""
    import json
    import re
    from .demonstration import load_demonstration_manifest

    tokens = set(re.findall(r"[a-z0-9]+", task_text.lower()))
    best = None
    best_score = -1
    for root in library_roots:
        root = Path(root)
        if not root.exists():
            continue
        for manifest_file in root.rglob("demonstration.json"):
            try:
                loaded = load_demonstration_manifest(manifest_file)
            except Exception:
                continue
            cand_tokens = set(re.findall(r"[a-z0-9]+", f"{loaded['task']} {loaded['scene']}".lower()))
            score = len(tokens & cand_tokens)
            if score > best_score:
                best_score = score
                best = (manifest_file, loaded)
    if best is None or best_score <= 0:
        raise ValueError("No matching verified local demonstration found")
    manifest_file, loaded = best
    return write_demonstration_manifest(
        output,
        kind=loaded["kind"],
        task=loaded["task"],
        scene=loaded["scene"],
        source=f"local_library:{manifest_file.parent.name}",
        frames=loaded["image_paths"],
        provenance={
            "matched_tokens": best_score,
            "original_manifest": str(manifest_file.resolve()),
            "original_source": loaded["source"],
        },
    )
