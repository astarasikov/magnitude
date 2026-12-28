"""demo.py - print each serving patch's impact before and after on synthetic data, against real `magnitude serve`
processes (the same scenarios the functional checks assert on, measured and printed instead of asserted).

    cd inference/evaluation
    uv run --no-project python references/functional/demo.py --base /path/installs/upstream --fix /path/installs/patched [WHAT...]

WHAT (default: all): patch2 patch3 patch5 patch6 patch7 patch8 patch9 overall
    patch2   MAGNITUDE_PREFIX_SCALE=4 vs unset: 4 concurrent sessions, wall, tokens re-prefilled, turns cached
    patch3   MAGNITUDE_EVENT_POLL_US=0 vs unset: median draft+verify round
    patch5   upstream vs patched: HTTP status of a 1500-exchange agent request with name-less tool results, and the
             time to first token of a 700-exchange one both serve (upstream renders the template quadratically)
    patch6   the Vulkan-instance crash, from source: crash count of upstream's parallel fixture tests before vs after
             (6 runs each) and the instance regression test (needs a clean checkout of the patch branch; ~30 min)
    patch7   MAGNITUDE_TUNING_BUDGET_S=606 vs unset, each without stored search results (the user's are moved aside and
             restored): cold 158K prefill (the 606 side searches on its load, ~11 min)
    patch8   MAGNITUDE_HOST_PREFIX_GB=40 vs unset: a 90K conversation pushed out by three others, its next turn's
             time to first token and the facts it retrieves (restored from host memory vs re-prefilled)
    patch9   MAGNITUDE_MAX_ACTIVE=1 vs unset: first token and end of three concurrent requests
    overall  upstream with its defaults vs patched with the recommended env: cold prefill and decode at 158K and
             25K, follow-up time to first token, median round cost, drafter yields (the performance summary)
Each scenario stops any running Magnitude service and leaves it stopped. ~2 h for all on an RTX 5080."""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

RECOMMENDED = {"MAGNITUDE_PREFIX_SCALE": "4", "MAGNITUDE_EVENT_POLL_US": "0", "MAGNITUDE_TUNING_BUDGET_S": "606",
               "MAGNITUDE_HOST_PREFIX_GB": "40", "MAGNITUDE_MAX_ACTIVE": "1"}


def table(title: str, rows: list[tuple[str, object, object]]) -> None:
    print(f"\n== {title}")
    print(f"   {'':34} {'before':>18} {'after':>18}")
    for name, before, after in rows:
        print(f"   {name:34} {before!s:>18} {after!s:>18}")


def patch2() -> None:
    from service import install, serve
    from test_patch2_prefix_scale import sessions
    with serve(install("FIX")):
        before = sessions()
    with serve(install("FIX"), MAGNITUDE_PREFIX_SCALE="4"):
        after = sessions()
    table("patch 2: MAGNITUDE_PREFIX_SCALE=4 (4 concurrent sessions x 8 turns, same build)", [
        ("wall, s", round(before[0]), round(after[0])),
        ("tokens re-prefilled", before[1], after[1]),
        ("later turns >80% cached (of 28)", before[2], after[2])])


def patch3() -> None:
    from test_patch3_event_poll import median_round
    before, after = median_round(), median_round(MAGNITUDE_EVENT_POLL_US="0")
    table("patch 3: MAGNITUDE_EVENT_POLL_US=0 (25K prompt, 3 requests, same build)", [
        ("median draft+verify round, ms", round(before, 1), round(after, 1))])


def patch5() -> None:
    from service import agent_request, chat, install, serve
    rows = {}
    for side, snapshot in (("before", install("BASE")), ("after", install("FIX"))):
        with serve(snapshot):
            long = chat(agent_request(1500))
            chat(agent_request(700))          # warm: same prefix, so the timed request below is render + a few tokens
            timed = chat(agent_request(700))
        rows[side] = (long, timed)
    table("patch 5: tool results carry their call's name (upstream vs patched)", [
        ("1500 exchanges: HTTP status", rows["before"][0]["status"], rows["after"][0]["status"]),
        ("1500 exchanges: prompt tokens served", rows["before"][0].get("prompt", "-"), rows["after"][0].get("prompt", "-")),
        ("700 exchanges, cached: time to first token, s", round(rows["before"][1].get("ttft") or 0, 2),
         round(rows["after"][1].get("ttft") or 0, 2))])


def patch6() -> None:
    """The Vulkan-instance crash is a thread-exit race inside the engine, not a request: it is reproduced from
    source by the engine-level runner (upstream's three drafted-fixture pressure tests in parallel, 6 runs on the code
    before the patch and 6 after; plus the `instance_tests` regression). Needs a clean checkout of serve-5080-clean."""
    import re
    import subprocess

    runner = Path(__file__).resolve().parent / "unit_before_after.sh"
    out = subprocess.run([str(runner)], env=dict(os.environ, ONLY="^6-"), capture_output=True, text=True,
                         cwd=runner.parents[3])
    lines = [line for line in out.stdout.splitlines() if line.startswith("6-")]
    rows = {}
    for line in lines:
        name, side, rest = line.split(maxsplit=2)
        rows.setdefault(name, {})[side] = re.sub(r"^exit \S+\s+", "", rest)
    table("patch 6: the process's Vulkan instance held (engine level, from source)",
          [(name, sides.get("before", "?"), sides.get("after", "?")) for name, sides in rows.items()])


def patch7() -> None:
    from test_patch7_tuning_budget import cold_prefill
    before, searched_before = cold_prefill("standard budget")
    after, searched_after = cold_prefill("606 s budget", MAGNITUDE_TUNING_BUDGET_S="606")
    table("patch 7: MAGNITUDE_TUNING_BUDGET_S=606 (no stored search results, cold ~158K prompt, same build)", [
        ("kernel choices searched (qualified)", searched_before, searched_after),
        ("cold prefill, tok/s", round(before), round(after))])


def patch8() -> None:
    from test_patch8_host_prefix import found, second_turn
    before, _, codes = second_turn()
    after, restored, _ = second_turn(MAGNITUDE_HOST_PREFIX_GB="40")
    table("patch 8: MAGNITUDE_HOST_PREFIX_GB=40 (a ~90K conversation after three others, same build)", [
        ("second turn: time to first token, s", round(before["ttft"], 1), round(after["ttft"], 1)),
        ("prompt tokens served from cache", before["cached"], after["cached"]),
        ("host restores", 0, restored),
        ("facts retrieved (of 4)", len(found(before, codes)), len(found(after, codes)))])


def patch9() -> None:
    from test_patch9_max_active import overlaps, three_at_once
    before, after = three_at_once(), three_at_once(MAGNITUDE_MAX_ACTIVE="1")
    table("patch 9: MAGNITUDE_MAX_ACTIVE=1 (three concurrent ~16K requests, same build)", [
        ("requests overlapping the previous one", overlaps(before), overlaps(after)),
        ("last request done after, s", round(before[-1][1], 1), round(after[-1][1], 1))])


def overall() -> None:
    from service import chat, install, serve
    from synth import corpus
    ask = ["\n\nWrite a numbered list of 200 distinct test cases for the code above, each 2-3 sentences.",
           "\n\nExplain, step by step, how the code above could be tested.",
           "\n\nList the classes defined above and what each one caches."]

    from service import rounds

    def probe(snapshot, **env):
        out = {}
        with serve(snapshot, **env) as served:
            for tokens in (158_000, 25_000):
                head = corpus(tokens)
                rows = [chat({"messages": [{"role": "user", "content": head + q}], "max_tokens": 1500,
                              "temperature": 0.6, "seed": 5, "reasoning_effort": "high"}) for q in ask]
                out[tokens] = (rows[0]["timings"].get("prompt_per_second") or 0,
                               statistics.median((r["timings"].get("predicted_per_second") or 0) for r in rows),
                               statistics.median(r["ttft"] or 0 for r in rows[1:]))
            events = served.events()
            out["round"] = statistics.median(rounds(events) or [0])
            out["yields"] = sum("runtime-yielded drafter" in line for line in events)
        return out

    before, after = probe(install("BASE")), probe(install("FIX"), **RECOMMENDED)
    rows = []
    for tokens in (158_000, 25_000):
        k = f"{tokens // 1000}K"
        rows += [(f"{k} cold prefill, tok/s", round(before[tokens][0]), round(after[tokens][0])),
                 (f"{k} decode, median of 3, tok/s", round(before[tokens][1], 1), round(after[tokens][1], 1)),
                 (f"{k} follow-up time to first token, s", round(before[tokens][2], 2), round(after[tokens][2], 2))]
    rows += [("median draft+verify round, ms", round(before["round"], 1), round(after["round"], 1)),
             ("drafter yields", before["yields"], after["yields"])]
    table("overall: upstream defaults vs patched with the recommended env", rows)
    print("   (decode medians swing ~+-15% with drafter acceptance; round cost, yields and cached-prefix TTFT are stable)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", required=True, help="upstream installation snapshot")
    parser.add_argument("--fix", required=True, help="patched installation snapshot")
    parser.add_argument("what", nargs="*", default=["patch2", "patch3", "patch5", "patch6", "patch7", "patch8", "patch9", "overall"])
    args = parser.parse_args()
    os.environ["MAGNITUDE_FUNCTIONAL_BASE"], os.environ["MAGNITUDE_FUNCTIONAL_FIX"] = args.base, args.fix
    for what in args.what:
        globals()[what]()


if __name__ == "__main__":
    main()
