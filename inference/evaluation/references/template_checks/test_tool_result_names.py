"""Reference check for the serving patch "tool results carry their call's name" (Muse Glimmer 1.5 on Magnitude).

The Muse Glimmer chat template resolves a tool result's name, when the message has none, by scanning every
message's tool calls for the matching id - once per tool result. Rendered by the reference environment
(jinja2 as transformers renders chat templates, the same set-up as `render_chat.py`), a session's render cost is
therefore quadratic in its length without names and linear with them, while the prompt text is identical. Magnitude's
native renderer bounds that cost with a step limit (2,000,000), which long OpenCode sessions hit (HTTP 400) until
the request builder passed `name`; the engine-side regression tests are `engine/chat/tests/tool_result_names.rs`.

Self-contained (jinja2 + pytest only; this directory has no conftest, unlike `tests/`, whose conftest needs the
references package's model dependencies):
    uv run --no-project --with jinja2 --with pytest pytest -q references/template_checks
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

jinja2 = pytest.importorskip("jinja2")
from jinja2 import nodes  # noqa: E402
from jinja2.ext import Extension  # noqa: E402
from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: E402


class GenerationTag(Extension):
    """transformers' `{% generation %}...{% endgeneration %}` (assistant-mask tracking): renders its body."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()

TEMPLATE = (Path(__file__).resolve().parents[3]
            / "engine/templates/tests/assets/Muse-Glimmer-1.5-30B.jinja")


class CountingMessages(list):
    """A message list that counts the items every `for ... in messages` loop pulls."""

    pulled = 0

    def __iter__(self):
        for item in super().__iter__():
            CountingMessages.pulled += 1
            yield item


def render(messages: list[dict]) -> tuple[str, int]:
    def raise_exception(message: str):
        raise ValueError(message)

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=["jinja2.ext.loopcontrols", GenerationTag])
    environment.filters["tojson"] = lambda value, indent=None: json.dumps(value, indent=indent, ensure_ascii=False)
    environment.globals["raise_exception"] = raise_exception
    environment.globals["strftime_now"] = lambda format: datetime(2026, 1, 1).strftime(format)
    template = environment.from_string(TEMPLATE.read_text())
    CountingMessages.pulled = 0
    text = template.render(messages=CountingMessages(messages), bos_token="", add_generation_prompt=True)
    return text, CountingMessages.pulled


def agent_session(exchanges: int, named: bool) -> list[dict]:
    messages = [{"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "Run the checks."}]
    for i in range(exchanges):
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{i}", "type": "function",
             "function": {"name": "bash", "arguments": {"command": f"echo {i}"}}}]})
        result = {"role": "tool", "tool_call_id": f"call_{i}", "content": str(i)}
        if named:
            result["name"] = "bash"
        messages.append(result)
    messages.append({"role": "user", "content": "Say OK."})
    return messages


def test_names_leave_the_prompt_unchanged():
    named, _ = render(agent_session(8, named=True))
    unnamed, _ = render(agent_session(8, named=False))
    assert named == unnamed


@pytest.mark.parametrize("exchanges", [100, 200])
def test_name_less_tool_results_make_the_render_quadratic(exchanges):
    _, named = render(agent_session(exchanges, named=True))
    _, unnamed = render(agent_session(exchanges, named=False))
    length = 2 * exchanges + 3
    # With names each message is visited a bounded number of times; without, every tool result scans them all.
    assert named <= 8 * length, f"named: {named} items pulled for {length} messages"
    assert unnamed >= exchanges * length, f"unnamed: {unnamed} items pulled for {length} messages"


def test_the_quadratic_term_doubles_twice_when_the_session_doubles():
    _, small = render(agent_session(100, named=False))
    _, large = render(agent_session(200, named=False))
    assert large > 3.5 * small, f"{small} -> {large} items: expected ~4x for a quadratic scan"
