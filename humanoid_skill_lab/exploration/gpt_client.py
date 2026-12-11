"""Credential-owning worker. Never imported by the simulation process."""
import base64
import hashlib
import json
import os
from pathlib import Path
import time

_WORKER_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class GPTError(RuntimeError):
    pass


def _encode_image(frame, detail="low"):
    path = Path(frame)
    raw = path.read_bytes()
    encoded = base64.b64encode(raw).decode()
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return (
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}", "detail": detail}},
        hashlib.sha256(raw).hexdigest(),
    )


class GPTClient:
    def __init__(self, config):
        from openai import OpenAI
        import httpx

        self.key = os.environ.get(config.get("key_env", "OPENAI_API_KEY")) or os.environ.get("GPT_API_KEY")
        use_env_endpoint = config.get("allow_env_endpoint_override", True)
        self.model = (os.environ.get("OPENAI_MODEL") if use_env_endpoint else None) or config.get("model")
        if not self.key or not self.model:
            raise GPTError("API credentials and a model must be explicitly configured")
        self.client = OpenAI(
            api_key=self.key,
            base_url=(os.environ.get("OPENAI_BASE_URL") if use_env_endpoint else None) or config.get("base_url"),
            timeout=config.get("timeout_seconds", 90),
            max_retries=0,
            http_client=httpx.Client(trust_env=config.get("trust_env", True)),
        )
        self.config = config

    def request_json(
        self,
        system,
        context,
        frames,
        output,
        *,
        demonstration_frames=(),
        image_detail="low",
        max_frames=4,
        mode="propose",
        extra_metadata=None,
    ):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        detail = self.config.get("image_detail", image_detail)
        content = [{"type": "text", "text": json.dumps(context, allow_nan=False)}]
        image_hashes = []
        for frame in list(frames)[:max_frames]:
            part, sha = _encode_image(frame, detail=detail)
            content.append(part)
            image_hashes.append(sha)
        if demonstration_frames:
            content.append(
                {
                    "type": "text",
                    "text": (
                        "Demonstration frames. Advisory only. It may contain visual or physical errors "
                        "and supplies no success evidence."
                    ),
                }
            )
            for frame in list(demonstration_frames)[:3]:
                part, sha = _encode_image(frame, detail="low")
                content.append(part)
                image_hashes.append(sha)

        started = time.monotonic()
        attempts = []
        response = None
        retries = self.config.get("retries", 0)
        if type(retries) is not int or not 0 <= retries <= 2:
            raise GPTError("Retry count must be an integer from zero to two")
        attempt_limit = min(retries + 1, context.get("remaining_budget", {}).get("calls", retries + 1))
        token_field = self.config.get("completion_token_field", "max_completion_tokens")
        if token_field not in {"max_tokens", "max_completion_tokens"}:
            raise GPTError("Unsupported completion token field")
        generation = {token_field: self.config.get("max_output_tokens", 5000)}
        effort = self.config.get("reasoning_effort", "low")
        if effort is not None:
            generation["reasoning_effort"] = effort
        for attempt in range(attempt_limit):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": content},
                    ],
                    response_format={"type": "json_object"},
                    **generation,
                )
                attempts.append({"attempt": attempt + 1, "status": "received"})
                break
            except Exception as error:
                attempts.append(
                    {
                        "attempt": attempt + 1,
                        "status": "api_error",
                        "type": type(error).__name__,
                        "http_status": getattr(error, "status_code", None),
                    }
                )
        usage = response.usage.model_dump() if response and response.usage else None
        metadata = {
            "mode": mode,
            "model": self.model,
            "credentials_configured": bool(self.key),
            "attempts": attempts,
            "worker_source_sha256": _WORKER_SOURCE_SHA256,
            "latency_seconds": time.monotonic() - started,
            "usage": usage,
            "usage_status": ("partial_unknown" if len(attempts) > 1 else "known") if usage else "unknown",
            "input_image_sha256": image_hashes,
            "prompt_sha256": hashlib.sha256(
                json.dumps({"system": system, "content": content}, sort_keys=True).encode()
            ).hexdigest(),
        }
        if extra_metadata:
            metadata.update(extra_metadata)
        (output / "call.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (output / "system_prompt.txt").write_text(system + "\n")
        if response is None:
            raise GPTError("API request failed; sanitized call metadata was saved")
        raw = response.choices[0].message.content or ""
        if self.key in raw:
            raise GPTError("Response contained credential material; response discarded")
        (output / "response.json").write_text(raw)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            raise GPTError("Model returned invalid JSON") from None

    def propose(self, context, frames, output, demonstration_frames=(), *, system_prompt=None):
        system = system_prompt or (
            "You improve bounded Unitree G1 skill programs from actual ScaleBFM/MuJoCo execution. "
            "Return one JSON object containing failure_hypothesis, skill, rule, next_experiment, expected_observation. "
            "Use ONLY the provided skill schema and permitted primitive interface. Do not change evaluator, scene, "
            "controller, or claim success without physics evidence. Rule status must be candidate and evidence must be the empty JSON object {}, never an array []. "
            "Rule fields: skill, skill_version, preconditions, add_effects, delete_effects, status, evidence. "
            "Predicates: visible(?object), hand_free(right), object_in_region(?object,?target), drawer_open(?drawer), holding(right,?object). "
            "All rule preconditions require contrastive verification; unknown is not false. "
            "Increment skill version by one. next_experiment and expected_observation must be strings, not arrays or objects. "
            "Each stage's optional success_when must be exactly ONE supported condition string, never a list or Boolean expression. "
            'Example rule: {"skill":"push_to_region","skill_version":2,"preconditions":["visible(?object)"],'
            '"add_effects":["object_in_region(?object,?target)"],"delete_effects":[],"status":"candidate","evidence":{}}. '
            "An unfinished primitive cannot be replaced by teleportation or joint commands."
        )
        extra = {"candidate_version": context["current_skill"]["version"] + 1} if "current_skill" in context else {}
        return self.request_json(
            system,
            context,
            frames,
            output,
            demonstration_frames=demonstration_frames,
            image_detail="low",
            mode="propose",
            extra_metadata=extra,
        )

    def perceive(self, prompt, context, frames, output, *, image_detail="high"):
        return self.request_json(
            prompt,
            context,
            frames,
            output,
            image_detail=image_detail,
            mode="perceive",
        )

    def plan(self, prompt, context, frames, output, *, image_detail="high"):
        return self.request_json(
            prompt,
            context,
            frames,
            output,
            image_detail=image_detail,
            mode="plan",
        )

    def select(self, prompt, context, frames, output, alternatives, *, image_detail="low"):
        labels = [chr(ord("A") + index) for index in range(len(alternatives))]
        if not 1 <= len(labels) <= 26:
            raise GPTError("Expected one to 26 alternatives")
        labeled_context = {**context, "choices": dict(zip(labels, alternatives, strict=True))}
        system = (
            f"{prompt} Return one JSON object containing exactly "
            '{"choice": "<CAPITAL_LETTER>", "reason": "<brief explanation>"} '
            f"where choice is one of {', '.join(labels)}."
        )
        result = self.request_json(
            system,
            labeled_context,
            frames,
            output,
            image_detail=image_detail,
            mode="select",
        )
        choice = result.get("choice") if isinstance(result, dict) else None
        if not isinstance(choice, str) or choice.strip().upper() not in labels:
            raise GPTError("Model returned an invalid choice label")
        selected_label = choice.strip().upper()
        selected = alternatives[labels.index(selected_label)]
        payload = {
            "choice": selected_label,
            "reason": result.get("reason", ""),
            "selected": selected,
        }
        (Path(output) / "response.json").write_text(json.dumps(payload, indent=2) + "\n")
        return selected


def worker(context_path, config_path, output, mode="propose"):
    config = json.loads(Path(config_path).read_text())
    context = json.loads(Path(context_path).read_text())
    try:
        client = GPTClient(config)
        if mode == "propose":
            frames = context.pop("image_paths", [])
            demonstration_frames = context.get("synthetic_demonstration", {}).pop("image_paths", [])
            online_frames = []
            for demonstration in context.get("online_demonstrations", []):
                paths = demonstration.pop("image_paths", [])
                if paths:
                    online_frames.append(paths[len(paths) // 2])
            demonstration_frames = (online_frames + demonstration_frames)[:3]
            system_prompt = context.pop("system_prompt", None)
            client.propose(context, frames, output, demonstration_frames, system_prompt=system_prompt)
        elif mode == "perceive":
            prompt = context.pop("prompt")
            frames = context.pop("image_paths", [])
            detail = context.pop("image_detail", "high")
            client.perceive(prompt, context, frames, output, image_detail=detail)
        elif mode == "plan":
            prompt = context.pop("prompt")
            frames = context.pop("image_paths", [])
            detail = context.pop("image_detail", "high")
            client.plan(prompt, context, frames, output, image_detail=detail)
        elif mode == "select":
            prompt = context.pop("prompt")
            frames = context.pop("image_paths", [])
            alternatives = context.pop("alternatives")
            detail = context.pop("image_detail", "low")
            client.select(prompt, context, frames, output, alternatives, image_detail=detail)
        else:
            raise GPTError(f"Unsupported worker mode: {mode}")
    except GPTError as error:
        # Only our sanitized errors are emitted. SDK error bodies are discarded.
        Path(output).mkdir(parents=True, exist_ok=True)
        (Path(output) / "worker_error.json").write_text(
            json.dumps({"type": "GPTError", "message": str(error)}) + "\n"
        )
        raise SystemExit(str(error)) from None
    except Exception as error:
        Path(output).mkdir(parents=True, exist_ok=True)
        (Path(output) / "worker_error.json").write_text(
            json.dumps({"type": type(error).__name__, "status": "worker_error"}) + "\n"
        )
        raise SystemExit("LLM worker initialization or response handling failed") from None
