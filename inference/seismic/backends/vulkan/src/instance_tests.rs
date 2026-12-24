//! Regression for the process's Vulkan instance (RTX 5080 serving patch). Destroying the last instance makes the
//! Vulkan loader unload every ICD (NVIDIA's `libnvidia-glcore` / `libnvidia-tls`, Mesa's drivers) and dropping the
//! `ash::Entry` unloads `libvulkan`, while threads that touched Vulkan still hold thread-specific data whose destructors
//! point into those libraries: such a thread exiting afterwards crashes (SIGSEGV in `__nptl_deallocate_tsd`). Seen with
//! the executor's drafted fixtures, three of upstream's own pressure tests in parallel crashing 3 runs out of 3.
//! Upstream-compatible: uses only `instance::instance()`; before the patch the instance dies with its last holder.
use std::sync::Arc;

/// Dropping every holder of the process's instance must not destroy it. Hosts without a Vulkan 1.3 loader run nothing.
#[test]
fn the_process_instance_outlives_its_last_holder() {
    let Ok(first) = crate::instance::instance() else { return };
    let weak = Arc::downgrade(&first);
    drop(first);
    assert!(weak.upgrade().is_some(), "the instance (and the libraries it loaded) stays for the process");
}
