"""Patch 2, `MAGNITUDE_PREFIX_SCALE=4`: the prefix cache's runtime cap is planned for one conversation, so concurrent
agent sessions evict each other and later turns re-prefill. Same build (drafter pinned solo in both), variable unset
vs 4; 4 sessions, unique ~50K-token preambles, 8 turns each. Measured: 302 vs 208 s, 346K vs 243K tokens
re-prefilled."""
import threading
import time

from service import chat, install, serve
from synth import corpus


def sessions(count=4, pad=50_000, turns=8):
    rows, lock = [], threading.Lock()

    def session(s):
        messages = [{"role": "user", "content": f"[session {s}]\n" + corpus(pad, 100 + s) + "\n\nReview this code."}]
        for turn in range(turns):
            row = chat({"messages": messages, "max_tokens": 200, "temperature": 0, "enable_thinking": False})
            with lock:
                rows.append(dict(row, turn=turn))
            messages = messages + [{"role": "assistant", "content": row["text"] or "ok"},
                                   {"role": "user", "content": "Next module:\n" + corpus(1500, 1000 * s + turn)}]

    start = time.time()
    threads = [threading.Thread(target=session, args=(s,)) for s in range(count)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    reprefilled = sum(r["prompt"] - r["cached"] for r in rows)
    cached = sum(r["cached"] > 0.8 * r["prompt"] for r in rows if r["turn"] > 0)
    return time.time() - start, reprefilled, cached


def test_a_scaled_prefix_cache_keeps_concurrent_sessions():
    with serve(install("FIX")):
        wall_before, reprefilled_before, cached_before = sessions()
    with serve(install("FIX"), MAGNITUDE_PREFIX_SCALE="4"):
        wall_after, reprefilled_after, cached_after = sessions()
    print(f"unset: {wall_before:.0f} s, {reprefilled_before} re-prefilled, {cached_before}/28 cached; "
          f"x4: {wall_after:.0f} s, {reprefilled_after} re-prefilled, {cached_after}/28 cached")
    assert reprefilled_after < 0.85 * reprefilled_before, "fewer tokens re-prefilled with the scaled cache"
    assert cached_after >= cached_before
