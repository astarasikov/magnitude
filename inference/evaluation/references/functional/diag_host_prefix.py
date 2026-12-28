"""diag_host_prefix.py - the patch 8 scenario (S ~90K tokens with four facts at ~10/35/60/85% depth, three
other ~90K conversations push it out, S's second turn asks for all four) with the host tier, against the
device-cache control (S's second turn right after its first). Prints, per run, how many facts were retrieved; a mode
is OK when it restored S and retrieved all four as the control does."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from test_patch8_host_prefix import VAULTS, found, second_turn

ALL = {
    "host tier": dict(MAGNITUDE_HOST_PREFIX_GB="40"),
}
modes = {name: ALL[name] for name in (sys.argv[1:] or ALL)}
control, _, codes = second_turn(others=False)
print(f"control (device cache): {len(found(control, codes))}/{len(VAULTS)} facts {control['text']!r} codes {codes}", flush=True)
for name, env in modes.items():
    out, restored, _ = second_turn(**env)
    facts = found(out, codes)
    verdict = "OK" if restored >= 1 and len(facts) == len(VAULTS) else "WRONG"
    print(f"{name}: {verdict} restores={restored} facts={len(facts)}/{len(VAULTS)} ttft={out['ttft']:.1f}s "
          f"cached={out['cached']}/{out['prompt']} {out['text']!r}", flush=True)
