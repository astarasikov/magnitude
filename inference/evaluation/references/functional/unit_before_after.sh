#!/bin/bash
# unit_before_after.sh [UPSTREAM_REF] - each patch's engine-level regression tests on the code BEFORE the patch (only
# the patch's non-test source files checked out from UPSTREAM_REF, default origin/main; the test files stay) and AFTER
# it (HEAD). Before must fail, after must pass. Logs: $OUT (default /tmp/serving-patches-unit)/<patch>-{before,after}.log
# and a summary table on stdout. ONLY=<regex> limits the run to matching patches (e.g. ONLY='^5-').
# Run with the service stopped and a clean working tree on the patch branch; ~45 min (release builds, GPU test).
# 6-vulkan-fixtures runs three of upstream's own drafted-fixture pressure tests in parallel: before the patch the
# process crashes at a thread exit (SIGSEGV, exit 101 from cargo), after it they pass.
set -u
REPO=$(cd "$(dirname "$0")/../../../.." && pwd); UPSTREAM=${1:-origin/main}; OUT=${OUT:-/tmp/serving-patches-unit}; mkdir -p "$OUT"
export PATH=$HOME/.cargo/bin:/usr/local/cuda-13.4/bin:$PATH CUDA_HOME=/usr/local/cuda-13.4
cd "$REPO"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "working tree not clean"; exit 1; }
[ -e inference/target/release/runtime ] || ln -sfn ../development/runtime inference/target/release/runtime
# patch | non-test source files of the patch | cargo test arguments (run from inference/)
PATCHES=(
  "2-prefix-scale|inference/engine/scheduler/src/prefix_cache.rs|-p magnitude-scheduler --lib -- prefix_scale_tests --nocapture"
  "3-event-poll|inference/seismic/backends/cuda/src/driver.rs|-p seismic-cuda --lib -- event_poll_tests --nocapture"
  "5-tool-names|inference/engine/chat/src/request.rs|-p magnitude-chat --test tool_result_names"
  "6-vulkan-instance|inference/seismic/backends/vulkan/src/instance.rs|-p seismic-vulkan --lib -- instance_tests"
  "6-vulkan-fixtures|inference/seismic/backends/vulkan/src/instance.rs|-p magnitude-executor --lib -- yields_optional_drafter_before_idle_class_and_prefix open_group_pressure_yields_bound_optional_drafter fixed_draft_policy_is_not_runtime_yieldable"
  "7-tuning-budget|inference/engine/executor/src/native/tuning/mod.rs inference/engine/src/options.rs|-p magnitude-engine --lib -- tuning_budget_tests --nocapture"
)
summary=()
for entry in "${PATCHES[@]}"; do
  IFS='|' read -r name files args <<< "$entry"
  [[ "$name" =~ ${ONLY:-.} ]] || continue
  for side in before after; do
    if [ $side = before ]; then git checkout -q "$UPSTREAM" -- $files; else git checkout -q HEAD -- $files; fi
    if [ "$name" = 6-vulkan-fixtures ]; then
      # A thread-exit race: count crashes over RUNS runs (default 6; before: usually several; after: none).
      crashes=0; : > "$OUT/$name-$side.log"
      for run in $(seq 1 ${RUNS:-6}); do
        (cd inference && timeout 2400 cargo test --release -q $args) > "$OUT/$name-$side.run" 2>&1
        grep -q SIGSEGV "$OUT/$name-$side.run" && crashes=$((crashes + 1))
        cat "$OUT/$name-$side.run" >> "$OUT/$name-$side.log"; rm -f "$OUT/$name-$side.run"
      done
      code=$crashes; result="$crashes of ${RUNS:-6} runs crashed (SIGSEGV at thread exit)"
    else
    (cd inference && timeout 2400 cargo test --release -q $args) > "$OUT/$name-$side.log" 2>&1
    code=$?
    result=$(grep -E '^test result' "$OUT/$name-$side.log" | tail -1 | sed -E 's/test result: (\w+)\. ([0-9]+) passed; ([0-9]+) failed.*/\1 \2 passed \3 failed/')
    [ -n "$result" ] || result="did not build/run (exit $code)"
    fi
    summary+=("$(printf '%-18s %-6s exit %-3s %s' "$name" "$side" "$code" "$result")")
    echo "${summary[-1]}"
  done
done
git checkout -q HEAD -- .
# Regression tests run on the patched code only: new API with no upstream counterpart (host tier), or a scenario
# upstream no longer fails (the drafter pin's pressure scenario: its evidence is the concurrent workload).
REGRESSION=(
  "1-drafter-pin|-p magnitude-executor --lib -- drafter_pin --include-ignored --test-threads 1"
  "8-host-tier-state|-p magnitude-state --lib -- host_tests"
)
for entry in "${REGRESSION[@]}"; do
  IFS='|' read -r name args <<< "$entry"
  [[ "$name" =~ ${ONLY:-.} ]] || continue
  (cd inference && timeout 2400 cargo test --release -q $args) > "$OUT/$name-regression.log" 2>&1
  code=$?
  result=$(grep -E '^test result' "$OUT/$name-regression.log" | tail -1 | sed -E 's/test result: (\w+)\. ([0-9]+) passed; ([0-9]+) failed.*/\1 \2 passed \3 failed/')
  [ -n "$result" ] || result="did not build/run (exit $code)"
  summary+=("$(printf '%-18s %-6s exit %-3s %s' "$name" "head" "$code" "$result")")
  echo "${summary[-1]}"
done
echo; echo "== summary (before must fail, after must pass; head = regression, must pass)"; printf '%s\n' "${summary[@]}"
