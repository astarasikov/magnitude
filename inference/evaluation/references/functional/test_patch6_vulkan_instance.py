"""Patch 6, the process's Vulkan instance stays loaded: upstream destroyed the instance with its last holder, which
unloads the Vulkan loader and every ICD (NVIDIA's libnvidia-glcore / libnvidia-tls, Mesa's drivers) while threads
that did device-level Vulkan work still hold thread-specific data whose destructors point into them; such a thread
exiting afterwards crashes (SIGSEGV in __nptl_deallocate_tsd).

The crash is a race inside the engine process, not something a request triggers (`magnitude-inference doctor` and
plain discovery threads do not reproduce it), so this check runs from source: `unit_before_after.sh ONLY='^6-'` builds
the engine twice - with upstream's `instance.rs` (before) and the patched one (after) - and runs the instance
regression test plus three of upstream's drafted-fixture pressure tests in parallel RUNS times (default 8). Measured
on an RTX 5080: 3-5 of 6 runs crash before, 0 of 6 after. Needs a clean checkout of serve-5080-clean, cargo and the
CUDA/Vulkan drivers; ~40 min. Set MAGNITUDE_FUNCTIONAL_SOURCE=1 to run it."""
import os
import re
import subprocess
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parent / "unit_before_after.sh"


def test_upstream_crashes_at_thread_exit_and_the_held_instance_does_not():
    if os.environ.get("MAGNITUDE_FUNCTIONAL_SOURCE") != "1":
        pytest.skip("builds the engine from source: set MAGNITUDE_FUNCTIONAL_SOURCE=1")
    runs = os.environ.get("RUNS", "8")
    out = subprocess.run([str(RUNNER)], env=dict(os.environ, ONLY="^6-", RUNS=runs), capture_output=True, text=True,
                         cwd=RUNNER.parents[3], timeout=4 * 3600)
    summary = {tuple(line.split()[:2]): line for line in out.stdout.splitlines() if line.startswith("6-")}
    print("\n".join(summary.values()))
    assert "working tree not clean" not in out.stdout, "commit or stash local changes first"
    assert "FAILED" in summary[("6-vulkan-instance", "before")], "before: the instance dies with its last holder"
    assert "ok" in summary[("6-vulkan-instance", "after")], "after: the instance outlives its last holder"
    crashed = lambda side: int(re.search(r"(\d+) of \d+ runs crashed", summary[("6-vulkan-fixtures", side)]).group(1))
    assert crashed("before") >= 1, f"before: upstream crashes at thread exit in some of {runs} runs"
    assert crashed("after") == 0, f"after: no crash in {runs} runs"
