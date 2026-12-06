//! Core traits, errors, schema-aware tabular types, and versioned artifact serialization
//! for the `mlkit-rs` classical machine learning toolkit.

pub mod artifact;
pub mod error;
pub mod table;
pub mod traits;

pub use artifact::{ARTIFACT_FORMAT_VERSION, Artifact};
pub use error::{MlError, Result};
pub use table::{CellValue, Column, DataType, Field, Row, Schema, Table, TableBuilder};
pub use traits::{
    FeatureImportances, Fit, FitTransform, Predict, PredictOne, PredictProba, SampleSet, TargetSet,
    Transform, TransformOne,
};
