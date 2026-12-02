"""Subprocess boundary for credential-isolated OpenAI API perception, planning, and exploration."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from humanoid_skill_lab.provenance import ROOT
from .gpt_client import GPTError

DEFAULT_LLM_CONFIG = ROOT / "humanoid_skill_lab/configs/llm.json"


def _sanitized_env(inherit_credentials=False):
    if inherit_credentials:
        return dict(os.environ)
    return {
        k: v
        for k, v in os.environ.items()
        if not any(token in k.upper() for token in ("API_KEY", "API_TOKEN", "AUTH_TOKEN"))
    }


def invoke_worker(
    mode,
    payload,
    llm_config,
    output,
    *,
    bashrc=False,
    inherit_credentials=False,
    timeout=300,
):
    """Invoke `humanoid_skill_lab llm-worker` in a short-lived subprocess and return parsed JSON."""
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    context_path = output.parent / f"{output.name}_context.json"
    context_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    command = [
        sys.executable,
        "-m",
        "humanoid_skill_lab",
        "llm-worker",
        "--mode",
        mode,
        "--context",
        str(context_path),
        "--llm-config",
        str(Path(llm_config).resolve()),
        "--output",
        str(output),
    ]
    env = _sanitized_env(inherit_credentials=inherit_credentials and not bashrc)
    if bashrc:
        command = ["bash", "-ic", "exec " + shlex.join(command)]
    # Never relay shell stderr: user startup scripts may print sensitive values.
    try:
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        output.mkdir(parents=True, exist_ok=True)
        (output / "worker_error.json").write_text(json.dumps({"type": "Timeout", "usage": "unknown"}) + "\n")
        raise GPTError("LLM worker timed out; API usage is unknown") from None
    if result.returncode:
        if (output / "worker_error.json").exists():
            failure = json.loads((output / "worker_error.json").read_text())
            if failure.get("type") == "GPTError":
                raise GPTError(failure["message"])
        raise GPTError("OpenAI worker failed; inspect sanitized call.json if present")
    return json.loads((output / "response.json").read_text())
