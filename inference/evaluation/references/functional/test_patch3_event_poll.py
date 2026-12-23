"""Patch 3, `MAGNITUDE_EVENT_POLL_US=0`: the host sleeps in cuEventSynchronize at each draft/verify boundary.
Same build, variable unset vs 0; 25K-token prompt, 3 requests of 1500 thinking tokens; the engine's own cost per
draft+verify round. Measured: 26.3 -> 23.5 ms (-11%)."""
import statistics

from service import chat, install, rounds, serve
from synth import corpus

QUESTIONS = ["\n\nWrite a numbered list of 200 distinct test cases for the code above, each 2-3 sentences.",
             "\n\nExplain, step by step, how the code above could be tested.",
             "\n\nList the classes defined above and what each one caches."]


def median_round(**env):
    head = corpus(25_000)
    with serve(install("FIX"), **env) as served:
        for q in QUESTIONS:
            chat({"messages": [{"role": "user", "content": head + q}], "max_tokens": 1500, "temperature": 0.6,
                  "seed": 5, "reasoning_effort": "high"})
        costs = rounds(served.events())
    assert costs, "the engine logged draft summaries"
    return statistics.median(costs)


def test_spinning_on_events_shortens_the_speculative_round():
    before = median_round()
    after = median_round(MAGNITUDE_EVENT_POLL_US="0")
    print(f"median draft+verify round: unset {before:.1f} ms, MAGNITUDE_EVENT_POLL_US=0 {after:.1f} ms")
    assert after < 0.95 * before
