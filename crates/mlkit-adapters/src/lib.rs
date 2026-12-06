//! Ecosystem adapters for integrating third-party Rust ML crates into `mlkit-rs`.

#[cfg(feature = "linfa")]
pub mod linfa_adapter;

#[cfg(feature = "linfa")]
pub use linfa_adapter::{FittedLinfaEstimator, LinfaEstimator};
