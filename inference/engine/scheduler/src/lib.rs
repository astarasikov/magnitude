//! Family-neutral request scheduling and execution ownership.
//!
//! The crate observes logical generation work, byte-denominated capacity, and
//! completion events. Model-family execution and protocol publication remain
//! in composition crates above this boundary.

pub mod domain;
mod host_prefixes;
pub mod owner;
pub mod policy;
pub mod prefix_cache;
#[cfg(test)]
mod prefix_scale_tests;
pub mod protocol;
pub mod publication;
pub mod round_driver;
pub mod serving;
pub mod worker;
pub use magnitude_executor::workload;

pub use policy::{PrefillAllowance, ServiceLimits};
