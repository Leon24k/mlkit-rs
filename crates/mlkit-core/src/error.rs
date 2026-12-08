//! Error types for the `mlkit-rs` ecosystem.

use thiserror::Error;

/// Convenience result alias used across all `mlkit-*` crates.
pub type Result<T> = std::result::Result<T, MlError>;

/// Unified error enum for training, transformation, model selection, and I/O.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MlError {
    /// Input matrix or table had an unexpected number of rows or columns.
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),

    /// Input contained no samples or no features.
    #[error("empty input: {0}")]
    EmptyInput(String),

    /// An estimator or transformer received invalid hyperparameters.
    #[error("invalid parameter `{name}`: {reason}")]
    InvalidParameter {
        /// Parameter name.
        name: String,
        /// Explanation of why the value is invalid.
        reason: String,
    },

    /// Data contained invalid values such as NaN/Inf where finite numbers were required.
    #[error("invalid data: {0}")]
    InvalidData(String),

    /// A column name or index was missing or had an incompatible data type.
    #[error("schema mismatch: {0}")]
    SchemaMismatch(String),

    /// An unseen category was encountered during transform with `HandleUnknown::Error`.
    #[error("unknown category `{category}` in column `{column}`")]
    UnknownCategory {
        /// Column name or index label.
        column: String,
        /// Unseen category value.
        category: String,
    },

    /// Cross-validation or splitting configuration was invalid for the dataset.
    #[error("invalid split configuration: {0}")]
    InvalidSplit(String),

    /// Numerical solver failed to converge or encountered a singular matrix.
    #[error("numerical failure: {0}")]
    NumericalError(String),

    /// Serialization or deserialization failed.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// Artifact version mismatch on load.
    #[error("unsupported artifact format version {found} (supported: {expected})")]
    UnsupportedArtifactVersion {
        /// Version found in the serialized artifact.
        found: u32,
        /// Version supported by this library build.
        expected: u32,
    },

    /// Underlying filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Error propagated from an external adapter crate (e.g., `linfa`).
    #[error("external adapter error: {0}")]
    External(String),
}

impl MlError {
    /// Helper for creating an [`MlError::InvalidParameter`] error.
    pub fn invalid_param(name: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::InvalidParameter {
            name: name.into(),
            reason: reason.into(),
        }
    }
}
