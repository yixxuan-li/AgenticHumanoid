"""Run a pinned Qwen vision-language snapshot for auditable proposals."""
import json
from pathlib import Path

from humanoid_skill_lab.provenance import canonical_hash, digest


def inference_inputs(snapshot, prompt, context, image_files):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16).eval().to("cuda")
    content = []
    for path in image_files:
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail((448, 448))
        content.append({"type": "image", "image": image})
    encoded = context if isinstance(context, str) else json.dumps(context)
    content.append({"type": "text", "text": f"Context:\n{encoded}\n\nInstruction:\n{prompt}"})
    messages = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to("cuda")
    return model, processor, inputs


def start_record(snapshot, prompt, context, images, output):
    snapshot, output = Path(snapshot), Path(output)
    output.mkdir(exist_ok=False, parents=True)
    image_files = [Path(image) for image in images]
    record = {"snapshot": str(snapshot.resolve()), "revision": snapshot.resolve().name,
              "prompt_sha256": canonical_hash([prompt, context]),
              "input_image_sha256": [digest(image) for image in image_files]}
    (output / "call.json").write_text(json.dumps(record, indent=2) + "\n")
    (output / "system_prompt.txt").write_text(prompt + "\n")
    (output / "context.json").write_text(json.dumps(context, indent=2) + "\n")
    return snapshot, image_files, output


def predict(snapshot, prompt, context, images, output):
    """Request a JSON object and keep the raw output for review."""
    import torch

    snapshot, image_files, output = start_record(snapshot, prompt, context, images, output)
    model, processor, inputs = inference_inputs(snapshot, prompt, context, image_files)
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=512)
    raw = processor.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    del tokens, inputs, model, processor
    torch.cuda.empty_cache()
    (output / "response.txt").write_text(raw + "\n")
    cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    result = json.loads(cleaned)
    (output / "response.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def select(snapshot, prompt, context, images, output, alternatives):
    """Score the LVLM's next token over named, bounded program alternatives."""
    import torch

    labels = [chr(ord("A") + index) for index in range(len(alternatives))]
    if not 1 <= len(labels) <= 26:
        raise ValueError("Expected one to 26 program alternatives")
    context = {**context, "choices": dict(zip(labels, alternatives, strict=True))}
    prompt += " Answer with exactly one capital choice letter, with no explanation."
    snapshot, image_files, output = start_record(snapshot, prompt, context, images, output)
    model, processor, inputs = inference_inputs(snapshot, prompt, context, image_files)
    tokens = [processor.tokenizer.encode(label, add_special_tokens=False) for label in labels]
    if not all(len(code) == 1 for code in tokens):
        raise ValueError("The pinned tokenizer does not encode the choice labels as single tokens")
    token_ids = [code[0] for code in tokens]
    with torch.inference_mode():
        prediction = model(**inputs, logits_to_keep=1).logits[0, -1, token_ids].float()
        scores = torch.softmax(prediction, dim=0).tolist()
    selected = int(prediction.argmax())
    del prediction, inputs, model, processor
    torch.cuda.empty_cache()
    response = {"choice": labels[selected], "scores": dict(zip(labels, scores, strict=True)),
                "selected": alternatives[selected]}
    (output / "response.json").write_text(json.dumps(response, indent=2) + "\n")
    return alternatives[selected]
