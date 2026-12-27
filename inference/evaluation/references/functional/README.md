# Before/after checks and demos of the RTX 5080 serving patches (branch serve-5080-up3)

Five patches on upstream Magnitude, each committed with its tests (numbered as first introduced: 1, `MAGNITUDE_DRAFTER_PIN`,
was dropped once upstream's own drafter-yield changes made it inert; 4, `MAGNITUDE_JINJA_MAX_STEPS`, once upstream scaled
the Jinja step budget with input size, #873/#878). For every patch there are three ways to see its
impact before and after:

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
bun run build --release && cp -a target/development /path/installs/patched      # on serve-5080-up3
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
| all | `references/functional/unit_before_after.sh` (`ONLY='^3-'` for one) | `references/functional` | `demo.py --base ... --fix ...` (all) or `overall` (adds median round cost and drafter yields, the stable measures) |

## Results on an RTX 5080 16 GB (upstream 35bf5b1f9, 2026-12-27)

Engine level (`unit_before_after.sh`, `proof/unit-up2.log` + `proof/unit-up3-7.log` in the work notes): every patch
fails before and passes after.

| patch | before (upstream's non-test sources) | after |
|---|---|---|
| 2 prefix scale | FAILED: cap stays planned, interleaved sessions lose their prefixes | ok |
| 3 event poll | FAILED: the polling child blocks like the blocking one | ok (spin wakes in ~4 us) |
| 5 tool names | FAILED 2 of 3: no `name`; the 1500-exchange Muse Glimmer render exceeds upstream's scaled step budget | ok 3 of 3 |
| 6 Vulkan instance | FAILED: the instance dies with its last holder; upstream's 3 drafted-fixture pressure tests in parallel crash **6 of 6** runs (SIGSEGV at thread exit) | ok; **0 of 6** |
| 7 tuning budget | FAILED: the served manifest keeps 60 s (`left: 60s, right: 606s`) | ok |

Functional checks (real `magnitude serve`, synthetic data; upstream `up-35bf5b1` vs patched):

| check | before | after |
|---|---|---|
| 2 prefix scale, 4 concurrent sessions x 8 turns | 316 s, 346K tokens re-prefilled, 26/28 later turns cached | 212 s, 244K, 28/28 |
| 3 event poll, 25K prompt | median draft+verify round 26.4 ms | 23.3 ms |
| 5 1500 name-less tool results | upstream HTTP 400 (step limit) | HTTP 200, 97,667 prompt tokens |
| 6 Vulkan instance | from source only (`MAGNITUDE_FUNCTIONAL_SOURCE=1`): see the engine-level row | |
| 7 tuning budget, no stored search results (2 runs) | 60 s: 14 kernel choices searched, cold 158K prefill 1291 tok/s (other run 1404) | 606 s: 80 searched, 1500 tok/s (other run 1501): +16% (+7%) |

Patch 7 note: once a long search has stored its results, every later load reads them under any budget (so the
check moves the user's stored search results aside). A short budget's outcome varies with what it reaches first
(1291-1404 tok/s over two from-scratch runs, 1311 on the new base's own 60 s state); 606 s: 1500-1520.

Whole-workload comparison (upstream defaults vs patched with the recommended env, same machine, see
`UPSTREAM-DELTA.md` in the work notes): cold 158K prefill 1280 -> 1520 tok/s, median round 28.1 -> 23.6 ms, 51-step
OpenCode replay 198.0 -> 155.1 s, 4 concurrent sessions 967 -> 534 s, the same sessions serially 478 -> 436 s, drafter
yields 4 -> 0. Decode medians swing ~+-15% with drafter acceptance; judge decode by the round cost.
