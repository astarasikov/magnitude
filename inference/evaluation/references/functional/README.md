# Before/after checks and demos of the RTX 5080 serving patches (branch serve-5080-up6)

Eight patches on upstream Magnitude, each committed with its tests (numbered as first introduced; 4,
`MAGNITUDE_JINJA_MAX_STEPS`, was dropped once upstream scaled the Jinja step budget with input size, #873/#878).
Patches 1, 8 and 9 serve concurrent agent clients (OpenCode subagents): the drafter pin, the host-memory prefix tier
and the request cap. For every patch there are three ways to see its impact before and after:

1. **Engine-level regression tests** (`cargo test`), placed beside the code they test. They use only API that exists
   upstream plus the patch's environment variable, so on the code before the patch they compile and FAIL for the
   behavioural reason. `unit_before_after.sh` proves it: it checks out upstream's version of only each patch's
   non-test source files, runs that patch's tests (must fail), restores the patch and runs them again (must pass).
2. **Functional checks** (`pytest`, this directory): black-box, real `magnitude serve` processes from installation
   snapshots, synthetic data (`synth.py`), assert the incorrect behaviour before and its absence after.
3. **Performance/impact demo** (`demo.py`): the same scenarios measured and printed side by side, plus `overall`, the
   upstream-defaults vs patched-with-recommended-env performance summary.

## Setup

```bash
cd inference                                   # the repository's inference/ directory
git fetch origin && git worktree add /tmp/mg-upstream origin/main
(cd /tmp/mg-upstream/inference && bun run build --release && cp -a target/development /path/installs/upstream)
bun run build --release && cp -a target/development /path/installs/patched      # on serve-5080-up6
```

Functional checks and demos need the whole GPU (sized for a 16 GB RTX 5080 with Muse Glimmer 1.5 30B IQ3_XXS + its
DFlash2 drafter, `MAGNITUDE_FUNCTIONAL_MODEL` to override), stop any running Magnitude service and leave it stopped.
GPU unit tests need NVRTC in `target/release/runtime` (`unit_before_after.sh` links `target/development/runtime`).

## Commands per patch (run from `inference/`; FUNC = `cd evaluation && MAGNITUDE_FUNCTIONAL_BASE=/path/installs/upstream MAGNITUDE_FUNCTIONAL_FIX=/path/installs/patched uv run --no-project --with pytest`)

| patch | engine-level test (`cargo test --release ...`) | functional check (`$FUNC pytest -s ...`) | demo (`$FUNC python references/functional/demo.py --base ... --fix ... WHAT`) |
|---|---|---|---|
| 2 `MAGNITUDE_PREFIX_SCALE=4` | `-p magnitude-scheduler --lib -- prefix_scale_tests` | `references/functional/test_patch2_prefix_scale.py` | `patch2` |
| 3 `MAGNITUDE_EVENT_POLL_US=0` | `-p seismic-cuda --lib -- event_poll_tests --nocapture` | `references/functional/test_patch3_event_poll.py` | `patch3` |
| 5 tool results carry `name` | `-p magnitude-chat --test tool_result_names`; reference renderer: `cd evaluation && uv run --no-project --with jinja2 --with pytest pytest references/template_checks` | `references/functional/test_patch5_tool_names.py` | `patch5` |
| 6 Vulkan instance held | `-p seismic-vulkan --lib -- instance_tests`; crash reproduction: `-p magnitude-executor --lib -- yields_optional_drafter_before_idle_class_and_prefix open_group_pressure_yields_bound_optional_drafter fixed_draft_policy_is_not_runtime_yieldable` (repeat: a thread-exit race) | `references/functional/test_patch6_vulkan_instance.py` with `MAGNITUDE_FUNCTIONAL_SOURCE=1` (from source: the crash is a thread-exit race inside the engine; `doctor` and plain discovery do not reproduce it) | `patch6` (runs the engine-level crash reproduction before/after from source, 6 runs each) |
| 7 `MAGNITUDE_TUNING_BUDGET_S=606` | `-p magnitude-engine --lib -- tuning_budget_tests` | `references/functional/test_patch7_tuning_budget.py` (each side without stored search results; the user's are moved aside and restored; the 606 side searches ~11 min) | `patch7` |
| 1 `MAGNITUDE_DRAFTER_PIN=1\|solo` (pinned automatically with the host tier) | regression: `-p magnitude-executor --lib -- drafter_pin --include-ignored --test-threads 1` (upstream 35bf5b1f9 no longer yields in the fixture's scenario; the evidence is the concurrent workload below) | - | - |
| 8 `MAGNITUDE_HOST_PREFIX_GB=40` | regression: `-p magnitude-state --lib -- host_tests` (round trip byte for byte, incremental = full copy, shared buffers, layout refusal) | `references/functional/test_patch8_host_prefix.py` (4 facts at 10/35/60/85% depth retrieved after eviction and host restore; device-cache control) | `patch8` |
| 9 `MAGNITUDE_MAX_ACTIVE=1` | - | `references/functional/test_patch9_max_active.py` (3 concurrent requests: unset they overlap, capped one at a time) | `patch9` |
| all | `references/functional/unit_before_after.sh` (`ONLY='^3-'` for one; regression section last) | `references/functional` | `demo.py --base ... --fix ...` (all) or `overall` (adds median round cost and drafter yields, the stable measures) |

## Results on an RTX 5080 16 GB (upstream 35bf5b1f9, 2026-12-28)

Engine level (`unit_before_after.sh`): patches 2, 3, 5, 6, 7 fail before and pass after (6: upstream's parallel
fixture tests crash 6 of 6 runs before, 0 of 6 after); regression tests of 1 and 8 pass.

Functional checks (upstream `up-35bf5b1` vs patched): 2: 4 concurrent sessions 316 -> 212 s, re-prefilled 346K ->
244K; 3: median draft+verify round 26.4 -> 23.3 ms; 5: 1500 name-less tool results HTTP 400 -> 200; 7: cold 158K
prefill without stored search results 1291 -> 1500 tok/s; 8: a 90K conversation evicted by three others: second turn
54.5 s re-prefill -> 0.5-2.5 s restore, all 4 facts retrieved (device-cache control likewise).

Agent workload (4 sessions x 16 turns, 70-115K-token histories, `tune/scripts/conc.sh` / `serial4.sh` in the work
notes; one run each; median [p10-p90]; step time includes the wait in the queue under the cap):

| | upstream, parallel | patched, parallel | upstream, serial | patched, serial |
|---|---|---|---|---|
| wall | 1010 s | 368 s | 545 s | 385 s |
| decode, tok/s | 27 [22-44] | 131 [104-220] | 112 [84-183] | 127 [105-175] |
| step time | 10.9 [3.0-211] s | 15.4 [5.2-49] s | 2.8 [1.0-34.8] s | 3.0 [1.0-16.7] s |
| tokens re-prefilled | 950K | 423K | 644K | 423K |

Parallel: patched (`MAGNITUDE_MAX_ACTIVE=1`) serves the 4 clients one at a time, so most of its gain is not sharing
the GPU between 4 requests; against upstream serving them one after another the gain is 545 -> 368 s. Serial: the
host tier re-reads a third fewer tokens and halves the slow tail; typical turns are unchanged.

Live OpenCode traffic (40 min, 227 requests of 50-155K tokens): 220 prompts served from cache, median prompt 0.6 s,
decode 132 tok/s, 2.7 s per request (before the host tier: 7 of 37 cached, 46 s median prompt).

Decode medians swing ~+-15% with drafter acceptance; the round cost, yields, cache hits and tokens re-prefilled are
the stable measures.
