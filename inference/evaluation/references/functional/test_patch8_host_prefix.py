"""Patch 8, `MAGNITUDE_HOST_PREFIX_GB=40`: the device prefix cache drops conversations under memory pressure, so with
several long agent sessions each one's next turn re-prefills its whole history. Same build, variable unset vs 40:
conversation S (~90K tokens) answers its first turn, three other ~90K conversations then push it out of the device
cache, and S's second turn is timed. Unset, it re-prefills (~50 s); with the host tier S's state was kept in host
memory and is restored (a PCIe copy).

Correctness is checked by retrieval, not by comparing greedy text: on long synthetic code the greedy continuation sits
on near-ties that flip between runs even on the device-cache path (prefill chunking and speculation change the last
bits of the logits). S's history holds four facts at ~10/35/60/85% of its depth; its second turn asks for all four.
Rows restored wrong anywhere would lose the fact stored there; the device-cache path is the control."""
import random
from datetime import datetime, timezone

from service import Served, chat, install, serve
from synth import corpus

VAULTS = ("Orion", "Vega", "Lyra", "Draco")


def history(seed: int) -> tuple[str, dict[str, str]]:
    """~90K tokens of synthetic code with one access code per vault at ~10/35/60/85% depth."""
    rnd = random.Random(seed)
    codes = {vault: str(rnd.randint(10_000_000, 99_999_999)) for vault in VAULTS}
    text = corpus(90_000, seed=seed)
    parts, at = [], 0
    for vault, depth in zip(VAULTS, (0.10, 0.35, 0.60, 0.85)):
        cut = text.index("\n\n", int(len(text) * depth)) + 2
        parts += [text[at:cut], f"# NOTE: the access code for vault {vault} is {codes[vault]}.\n\n"]
        at = cut
    return "".join(parts + [text[at:]]), codes


FIRST = "\n\nWhat is the access code for vault Vega? Answer with the number only."
SECOND = ("List the access codes for vaults Orion, Vega, Lyra and Draco, in that order, as four numbers separated by "
          "commas, nothing else.")


def turn(messages: list[dict]) -> dict:
    out = chat({"messages": messages, "max_tokens": 64, "temperature": 0, "enable_thinking": False})
    assert out["status"] == 200, out
    return out


def second_turn(others: bool = True, **env) -> tuple[dict, int, dict[str, str]]:
    """S's second turn, after three other long conversations ran (`others`) or right after its first: its result,
    how many host restores the engine logged, and S's codes."""
    text, codes = history(11)
    first = [{"role": "user", "content": "[S]\n" + text + FIRST}]
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    with serve(install("FIX"), **env):
        answer = turn(first)
        for seed in (12, 13, 14) if others else ():
            turn([{"role": "user", "content": f"[{seed}]\n" + history(seed)[0] + FIRST}])
        second = turn(first + [{"role": "assistant", "content": answer["text"]}, {"role": "user", "content": SECOND}])
        restored = sum("prefix restored from host memory" in line for line in Served(started).events())
    return second, restored, codes


def found(out: dict, codes: dict[str, str]) -> list[str]:
    return [vault for vault in VAULTS if codes[vault] in out["text"]]


def test_a_dropped_conversation_resumes_from_host_memory():
    before, restored_before, codes = second_turn()
    after, restored_after, _ = second_turn(MAGNITUDE_HOST_PREFIX_GB="40")
    cached, _, _ = second_turn(others=False)
    print(f"second turn of a ~{before['prompt']}-token conversation after 3 others: unset {before['ttft']:.1f} s to first "
          f"token ({before['cached']} cached, {restored_before} host restores); MAGNITUDE_HOST_PREFIX_GB=40 "
          f"{after['ttft']:.1f} s ({after['cached']} cached, {restored_after} host restores)")
    print(f"codes {codes}; restored from host {after['text']!r}; device cache {cached['text']!r}; re-prefilled "
          f"{before['text']!r}")
    assert restored_before == 0 and restored_after >= 1, "the host tier restored the dropped conversation"
    assert after["cached"] > 0.9 * after["prompt"], "the restored prefix served the prompt"
    assert after["ttft"] < 0.3 * before["ttft"], "a restore is far faster than the re-prefill"
    assert found(cached, codes) == list(VAULTS), "control: the device-cache path retrieves every fact"
    assert found(after, codes) == list(VAULTS), "the restored history retrieves every fact at every depth"
