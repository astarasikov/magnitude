"""A real `magnitude serve` for the functional checks: started from an installation snapshot with exactly the given
environment, the model loaded, requests streamed, engine log events read back, and stopped again.

Configuration (environment of the pytest run):
    MAGNITUDE_FUNCTIONAL_BASE   upstream installation snapshot (directory holding installation.json)
    MAGNITUDE_FUNCTIONAL_FIX    patched installation snapshot (serve-5080-clean)
    MAGNITUDE_FUNCTIONAL_MODEL  model id (default: Muse Glimmer 1.5 30B IQ3_XXS, which the checks were sized for)
    MAGNITUDE_CLI               the `magnitude` CLI (default ~/.magnitude/bin/magnitude)
The checks need the whole GPU: any running Magnitude service is stopped first and stays stopped."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest

CLI = Path(os.environ.get("MAGNITUDE_CLI", Path.home() / ".magnitude/bin/magnitude"))
MODEL = os.environ.get("MAGNITUDE_FUNCTIONAL_MODEL",
                       "hf:magnitudedev/Muse-Glimmer-1.5-30B-GGUF/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf")
URL = "http://127.0.0.1:8080/inference/v1/chat/completions"
LOGS = Path.home() / ".magnitude/logs"


def install(which: str) -> Path:
    value = os.environ.get(f"MAGNITUDE_FUNCTIONAL_{which}")
    if not value:
        pytest.skip(f"MAGNITUDE_FUNCTIONAL_{which} (an installation snapshot) is not set")
    path = Path(value)
    if not (path / "installation.json").is_file():
        pytest.fail(f"{path} holds no installation.json")
    return path


def _status(text: str) -> bool:
    return bool(text) and any(line.split()[:1] == ["Runtime"] and "Ready" in line for line in text.splitlines())


def _cli(*args: str) -> str:
    return subprocess.run([str(CLI), *args], capture_output=True, text=True, timeout=120).stdout


def stop_all() -> None:
    for line in subprocess.run(["pgrep", "-f", "[m]agnitude serve"], capture_output=True, text=True).stdout.split():
        try:
            os.kill(int(line), signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _ in range(60):
        if not subprocess.run(["pgrep", "-f", "[m]agnitude serve"], capture_output=True).stdout:
            return
        time.sleep(1)


class Served:
    def __init__(self, started: str):
        self.started = started

    def events(self) -> list[str]:
        """Engine log lines written since this service loaded the model (across a log rotation)."""
        lines = []
        for name in ("inference.log.1", "inference.log"):
            path = LOGS / name
            if path.exists():
                lines += [line for line in path.read_text(errors="replace").splitlines() if line[:19] >= self.started]
        return lines


@contextmanager
def serve(snapshot: Path, **env: str):
    """`magnitude serve` on `snapshot` with exactly `env` (MAGNITUDE_* from the caller's shell removed)."""
    stop_all()
    environment = {k: v for k, v in os.environ.items() if not k.startswith("MAGNITUDE_")}
    environment.update(env, MAGNITUDE_ICN_PATH=str(snapshot / "installation.json"))
    process = subprocess.Popen([str(CLI), "serve"], env=environment, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        for _ in range(60):
            if _status(_cli("status")):
                break
            time.sleep(2)
        _cli("models", "load", MODEL)
        for _ in range(720):
            if _status(_cli("models", "show", MODEL)):
                break
            time.sleep(5)
        else:
            pytest.fail("the model did not load")
        yield Served(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"))
    finally:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=120)
        stop_all()


def chat(body: dict, timeout: float = 7200) -> dict:
    """One streamed completion: status, prompt/cached tokens, engine timings, text."""
    body = dict(body, model=MODEL, stream=True, stream_options={"include_usage": True})
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = {"status": 200, "text": "", "usage": None, "timings": {}, "ttft": None}
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[5:])
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                    if piece and out["ttft"] is None:
                        out["ttft"] = time.time() - started
                    out["text"] += delta.get("content") or ""
                out["usage"] = chunk.get("usage") or out["usage"]
                out["timings"] = chunk.get("timings") or out["timings"]
    except urllib.error.HTTPError as error:
        return {"status": error.code, "error": error.read().decode(errors="replace")[-300:]}
    usage = out["usage"] or {}
    out["prompt"] = usage.get("prompt_tokens")
    out["cached"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return out


def agent_request(exchanges: int) -> dict:
    """An OpenAI-shaped agent request: `exchanges` tool calls, each answered by a tool result WITHOUT `name` (as
    OpenCode sends them)."""
    messages = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Run the checks."}]
    for i in range(exchanges):
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "type": "function",
                         "function": {"name": "bash", "arguments": json.dumps({"command": f"echo {i}"})}}]})
        messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": str(i)})
    messages.append({"role": "user", "content": "Say OK."})
    return {"messages": messages, "max_tokens": 8, "enable_thinking": False,
            "tools": [{"type": "function", "function": {"name": "bash", "description": "run a shell command",
                       "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]}


def rounds(events: list[str]) -> list[float]:
    """Each drafted request's cost per draft+verify round (ms) from the engine's draft summaries."""
    import re

    costs = []
    for line in events:
        match = re.search(r"draft summary .*? neural=(\d+).*?draft_ms=([\d.]+) verify_ms=([\d.]+)", line)
        if match and int(match.group(1)) > 0:
            costs.append(float(match.group(2)) + float(match.group(3)))
    return costs
