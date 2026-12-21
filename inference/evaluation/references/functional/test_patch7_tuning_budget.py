"""Patch 7, `MAGNITUDE_TUNING_BUDGET_S=606`: a served load tunes its kernels within a fixed 60 s budget, which on an RTX
5080 expires before the K8V4 attention units are searched, so they run their canonical defaults (prefill attention
682 vs 498 us per launch). Same build, variable unset vs 606, each side WITHOUT stored search results: once a long
search has stored its results they serve later loads under any budget, so with the user's records both sides would
read the same ones. The user's search results (`tuning/`, `evidence/` in the kernel cache) are moved aside for the
test and always restored; compiled kernels and machine measurements stay (without the latter the planner caps the
context below the prompt). One cold ~158K-token prompt per side, 8 output tokens. The 606 side searches on its load
(~11 min on a 5080). Asserted: the longer budget leaves more kernel units searched (\"qualified\") instead of on
their canonical defaults, and cold prefill is faster. Measured from scratch (2026-12-27, two runs): searched choices 14 -> 80,
cold 158K prefill 1291 -> 1500 tok/s (+16%) and 1404 -> 1501 (+7%); a short budget's result varies with what it
reaches first, 606 s does not."""
import contextlib
import shutil
from datetime import datetime, timezone
from pathlib import Path

from service import Served, chat, install, serve
from synth import corpus

KERNELS = Path.home() / ".magnitude" / "cache" / "kernels"
RESULTS = ("tuning", "evidence")
SAVED = KERNELS.with_name("kernels.search-results-saved-by-functional-test")


def _restore() -> None:
    for name in RESULTS:
        if (SAVED / name).exists():
            shutil.rmtree(KERNELS / name, ignore_errors=True)
            (SAVED / name).rename(KERNELS / name)
    shutil.rmtree(SAVED, ignore_errors=True)


@contextlib.contextmanager
def no_stored_search_results():
    """The user's stored search results moved aside (restored afterwards, also at the next run if an earlier one was
    killed before it could restore)."""
    _restore()
    SAVED.mkdir()
    for name in RESULTS:
        if (KERNELS / name).exists():
            (KERNELS / name).rename(SAVED / name)
    try:
        yield
    finally:
        _restore()


def searched_choices(lines: list[str]) -> int:
    """Kernel-unit choices a load reported as searched (qualified) rather than canonical defaults."""
    return sum("qualified)" in line and "unqualified)" not in line for line in lines)


def cold_prefill(tag: str, **env) -> tuple[float, int]:
    prompt = f"[{tag}]\n" + corpus(158_000) + "\n\nSay OK."
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    with no_stored_search_results(), serve(install("FIX"), **env):
        out = chat({"messages": [{"role": "user", "content": prompt}], "max_tokens": 8, "temperature": 0,
                    "enable_thinking": False})
        searched = searched_choices(Served(started).events())
    assert out["status"] == 200 and out["cached"] == 0, out
    return out["prompt"] / out["ttft"], searched


def test_a_longer_tuning_budget_speeds_up_long_prefill():
    (before, searched_before) = cold_prefill("standard budget")
    (after, searched_after) = cold_prefill("606 s budget", MAGNITUDE_TUNING_BUDGET_S="606")
    print(f"without stored search results: unset {searched_before} searched choices, cold 158K prefill {before:.0f} "
          f"tok/s; MAGNITUDE_TUNING_BUDGET_S=606 {searched_after} searched, {after:.0f} tok/s")
    assert searched_after > searched_before, "the longer budget searches more kernel units"
    assert after > 1.04 * before
