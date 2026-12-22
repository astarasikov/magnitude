"""Patch 9, `MAGNITUDE_MAX_ACTIVE=1`: an agent client (OpenCode subagents) sends several long requests at once; on one
GPU they share it, each decodes slower and their states evict each other's cached prefixes. Same build, variable unset
vs 1: three requests of ~16K tokens sent together. Unset, their decoding overlaps; with the cap the server starts one
at a time, first come first served: each request's first token comes after the previous one finished. (The workload
effect, with the host prefix tier: 4 agent sessions x 16 turns of 70-115K tokens, all at once, 368 s vs 1010 s on
upstream, which runs them concurrently.)"""
import threading
import time

from service import chat, install, serve
from synth import corpus


def three_at_once(**env) -> list[tuple[float, float]]:
    """(first token, end) seconds after the send of each of three concurrent requests, in order of first token."""
    prompts = [f"[{i}]\n" + corpus(16_000, seed=40 + i) + "\n\nSummarise the code above in ten bullet points." for i in range(3)]
    spans: list[tuple[float, float]] = []
    with serve(install("FIX"), **env):
        chat({"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 4})  # warm
        sent = time.time()

        def run(prompt):
            started = time.time()
            out = chat({"messages": [{"role": "user", "content": prompt}], "max_tokens": 200, "temperature": 0,
                        "enable_thinking": False})
            assert out["status"] == 200, out
            spans.append((started - sent + out["ttft"], time.time() - sent))

        threads = [threading.Thread(target=run, args=(prompt,)) for prompt in prompts]
        [thread.start() for thread in threads]
        [thread.join() for thread in threads]
    return sorted(spans)


def overlaps(spans: list[tuple[float, float]]) -> int:
    """How many requests produced their first token before the previous one (by first token) had finished."""
    return sum(first < previous_end - 0.05 for (_, previous_end), (first, _) in zip(spans, spans[1:]))


def test_the_cap_serves_concurrent_requests_one_at_a_time():
    before = three_at_once()
    after = three_at_once(MAGNITUDE_MAX_ACTIVE="1")
    print(f"first token / end (s): unset {[(round(a, 1), round(b, 1)) for a, b in before]}; "
          f"MAGNITUDE_MAX_ACTIVE=1 {[(round(a, 1), round(b, 1)) for a, b in after]}")
    assert overlaps(before) >= 1, "unset, concurrent requests decode together"
    assert overlaps(after) == 0, "capped, each request starts after the previous one finished"
