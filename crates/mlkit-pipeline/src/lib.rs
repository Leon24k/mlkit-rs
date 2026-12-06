//! Composable static & dynamic machine learning pipelines and mixed-type [`ColumnTransformer`].

pub mod column_transformer;
pub mod pipeline;

pub use column_transformer::{ColumnTransformer, FittedColumnTransformer, Remainder};
pub use pipeline::{
    Chain, EstimatorPipeline, FittedChain, FittedNumericPipeline, FittedNumericStep,
    FittedPipeline, Identity, NumericPipeline, NumericStep, Pipeline, SupervisedChain,
    UnsupervisedStep,
};
