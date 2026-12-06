//! Ecosystem adapters for integrating third-party Rust ML crates into `mlkit-rs`.
//!
//! | Feature     | Module                | Bridges                                    |
//! |-------------|-----------------------|--------------------------------------------|
//! | `linfa`     | `linfa_adapter`       | any `linfa 0.9` estimator                  |
//! | `arrow`     | `arrow_adapter`       | Arrow `RecordBatch` ⇄ `Table`              |
//! | `polars`    | `polars_adapter`      | Polars `DataFrame` ⇄ `Table`               |
//! | `perpetual` | `perpetual_adapter`   | `perpetual` hyperparameter-free GBM (experimental: tracks a pre-release) |

#[cfg(feature = "arrow")]
pub mod arrow_adapter;
#[cfg(feature = "linfa")]
pub mod linfa_adapter;
#[cfg(feature = "perpetual")]
pub mod perpetual_adapter;
#[cfg(feature = "polars")]
pub mod polars_adapter;

#[cfg(feature = "arrow")]
pub use arrow_adapter::{table_from_record_batch, table_to_record_batch};
#[cfg(feature = "linfa")]
pub use linfa_adapter::{FittedLinfaEstimator, LinfaEstimator};
#[cfg(feature = "perpetual")]
pub use perpetual_adapter::{
    FittedPerpetualClassifier, FittedPerpetualRegressor, PerpetualClassifier, PerpetualRegressor,
};
#[cfg(feature = "polars")]
pub use polars_adapter::{table_from_dataframe, table_to_dataframe};
