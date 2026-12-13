//! Model selection utilities: data splitters, cross-validation, metrics,
//! [`GridSearchCV`], [`RandomizedSearchCV`], successive halving
//! ([`HalvingGridSearchCV`], [`HalvingRandomSearchCV`]), nested CV, and model inspection.

pub mod cv;
pub mod distributions;
pub mod halving;
pub mod inspection;
pub mod metrics;
pub mod search;
pub mod split;

pub use cv::{
    CrossValidateResult, CvSummary, cross_val_score, cross_validate, nested_cross_val_score,
};
pub use distributions::{Choice, Distribution, IntUniform, LogUniform, Uniform};
pub use halving::{
    HalvingGridSearchCV, HalvingIteration, HalvingRandomSearchCV, HalvingSearchResult,
};
pub use inspection::{PermutationImportance, RFECV, RfecvResult, permutation_importance};
pub use metrics::{
    ClassificationMetric, RegressionMetric, accuracy, confusion_matrix, f1_binary, f1_macro,
    f1_weighted, log_loss, mae, mape, mse, precision_binary, r2_score, recall_binary, rmse,
    roc_auc_score,
};
pub use search::{
    CvResultRow, GridSearchCV, RandomizedSearchCV, SearchResult, cartesian2, cartesian3,
};
pub use split::{
    GroupKFold, KFold, Split, StratifiedKFold, TimeSeriesSplit, TrainTestSplit, train_test_split,
    train_test_split_stratified,
};

/// RNG type handed to [`RandomizedSearchCV`] samplers and [`Distribution::sample`].
pub type SearchRng = rand_chacha::ChaCha8Rng;

/// Result alias used by `#[derive(ParamSpace)]`-generated builders.
pub type ParamResult<T> = mlkit_core::Result<T>;

#[doc(hidden)]
pub fn param_error(name: &str, reason: &str) -> mlkit_core::MlError {
    mlkit_core::MlError::invalid_param(name, reason)
}

/// A field cannot be named `build`: the generated builders already have `build()`.
///
/// ```compile_fail
/// use mlkit_model_selection::ParamSpace;
///
/// #[derive(Debug, Clone, ParamSpace)]
/// #[param_space(crate = "mlkit_model_selection")]
/// struct Params {
///     build: usize,
/// }
/// ```
#[cfg(feature = "derive")]
pub use mlkit_derive::ParamSpace;
