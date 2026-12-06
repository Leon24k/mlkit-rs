//! Model selection utilities: data splitters, cross-validation, metrics,
//! [`GridSearchCV`], and [`RandomizedSearchCV`].

pub mod cv;
pub mod distributions;
pub mod inspection;
pub mod metrics;
pub mod search;
pub mod split;

pub use cv::{CrossValidateResult, CvSummary, cross_val_score, cross_validate};
pub use distributions::{Choice, Distribution, IntUniform, LogUniform, Uniform};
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

#[cfg(feature = "derive")]
pub use mlkit_derive::ParamSpace;
