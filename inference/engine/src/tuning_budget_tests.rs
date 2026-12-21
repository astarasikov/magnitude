//! Regression for `MAGNITUDE_TUNING_BUDGET_S` (RTX 5080 serving patch). A served load tunes its kernels within
//! `STANDARD_TUNING_BUDGET` (60 s); on an RTX 5080 with Muse Glimmer 1.5 30B that expires before the K8V4 attention
//! units are searched, so they run their canonical defaults (prefill attention 682 vs 498 us per launch at 25K,
//! cold 158K prefill 1311 vs 1520 tok/s, replay 167.6 vs 155.1 s with the patch at 606 s).
//!
//! Upstream-compatible: the test uses only upstream API plus the environment variable, so on the code before the
//! patch it compiles and FAILS (the variable is ignored and the served manifest keeps 60 s). The variable is set and
//! cleared inside one test so no other test sees it.
use crate::options::tests::manifest_with_kernel_cache;
use magnitude_executor::STANDARD_TUNING_BUDGET;
use std::time::Duration;

const VARIABLE: &str = "MAGNITUDE_TUNING_BUDGET_S";

fn served_budget(value: Option<&str>) -> Duration {
    // SAFETY: only this test touches the variable, and it restores it before returning.
    unsafe {
        match value {
            Some(value) => std::env::set_var(VARIABLE, value),
            None => std::env::remove_var(VARIABLE),
        }
    }
    let budget = manifest_with_kernel_cache(None).tuning.budget;
    unsafe { std::env::remove_var(VARIABLE) };
    budget
}

#[test]
fn served_tuning_budget_follows_the_variable() {
    assert_eq!(served_budget(Some("606")), Duration::from_secs(606), "the served load tunes within the set budget");
    assert_eq!(served_budget(Some(" 120 ")), Duration::from_secs(120), "surrounding blanks are ignored");
    assert_eq!(served_budget(None), STANDARD_TUNING_BUDGET, "unset = the standard budget");
    assert_eq!(served_budget(Some("")), STANDARD_TUNING_BUDGET, "empty = unset");
}
