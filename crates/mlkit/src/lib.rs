//! # `mlkit` — Pure-Rust Classical Machine Learning Toolkit
//!
//! `mlkit` brings scikit-learn's end-to-end tabular workflow to Rust with compile-time
//! typestate safety, zero C/BLAS build dependencies, native pure-Rust Gradient Boosting,
//! mixed-type [`pipeline::ColumnTransformer`], leak-free parallel [`model_selection::GridSearchCV`],
//! versioned [`core::Artifact`] serialization, and sub-millisecond single-row inference (`predict_one`).
//!
//! ## Sub-modules
//! - [`core`] — Traits (`Fit`, `Transform`, `Predict`, `PredictProba`, `PredictOne`), `Table`/`Row`/`Schema`, `Artifact`, `MlError`
//! - [`preprocessing`] — Scalers, imputers, encoders, feature selectors, element-wise transforms
//! - [`pipeline`] — Static fluent `Pipeline`, enum-backed `NumericPipeline`, mixed-type `ColumnTransformer`
//! - [`model_selection`] — Splitters (`train_test_split`, `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`), metrics, `cross_val_score`, `GridSearchCV`, `RandomizedSearchCV`
//! - [`ensemble`] — Pure-Rust `RidgeRegression`, `LogisticRegression`, CART trees, parallel `RandomForest`, native `GradientBoosting`
//! - `adapters` (features `linfa`, `arrow`, `polars`, `perpetual`) — `linfa 0.9` estimators,
//!   Arrow `RecordBatch` / Polars `DataFrame` ⇄ `Table`, and the `perpetual` GBM
#![doc(html_logo_url = "https://raw.githubusercontent.com/Leon24k/mlkit-rs/main/assets/logo.png")]

pub use mlkit_core as core;
pub use mlkit_ensemble as ensemble;
pub use mlkit_model_selection as model_selection;
pub use mlkit_pipeline as pipeline;
pub use mlkit_preprocessing as preprocessing;
pub use ndarray;

#[cfg(any(
    feature = "linfa",
    feature = "arrow",
    feature = "polars",
    feature = "perpetual"
))]
pub use mlkit_adapters as adapters;

/// Convenient re-exports of the most commonly used traits, types, and algorithms.
pub mod prelude {
    pub use mlkit_core::{
        Artifact, CellValue, Column, DataType, FeatureImportances, Field, Fit, FitTransform,
        MlError, Predict, PredictOne, PredictProba, Result, Row, SampleSet, Schema, Table,
        TargetSet, Transform, TransformOne,
    };
    pub use mlkit_ensemble::{
        ClassificationCriterion, DecisionTreeClassifier, DecisionTreeRegressor,
        FittedDecisionTreeClassifier, FittedDecisionTreeRegressor,
        FittedGradientBoostingClassifier, FittedGradientBoostingRegressor,
        FittedHistGradientBoostingClassifier, FittedHistGradientBoostingRegressor,
        FittedLogisticRegression, FittedRandomForestClassifier, FittedRandomForestRegressor,
        FittedRidgeRegression, GradientBoostingClassifier, GradientBoostingRegressor,
        HistGradientBoostingClassifier, HistGradientBoostingRegressor, LogisticRegression,
        MaxFeatures, RandomForestClassifier, RandomForestRegressor, RegressionLoss,
        RidgeRegression,
    };
    pub use mlkit_model_selection::{
        Choice, ClassificationMetric, CvSummary, Distribution, GridSearchCV, GroupKFold,
        HalvingGridSearchCV, HalvingIteration, HalvingRandomSearchCV, HalvingSearchResult,
        IntUniform, KFold, LogUniform, ParamSpace, PermutationImportance, RFECV,
        RandomizedSearchCV, RegressionMetric, RfecvResult, SearchResult, SearchRng, Split,
        StratifiedKFold, TimeSeriesSplit, TrainTestSplit, Uniform, accuracy, cartesian2,
        cartesian3, confusion_matrix, cross_val_score, cross_validate, f1_binary, f1_macro,
        f1_weighted, log_loss, mae, mape, mse, nested_cross_val_score, permutation_importance,
        precision_binary, r2_score, recall_binary, rmse, roc_auc_score, train_test_split,
        train_test_split_stratified,
    };
    pub use mlkit_pipeline::{
        ColumnTransformer, EstimatorPipeline, FittedColumnTransformer, FittedNumericPipeline,
        FittedPipeline, NumericPipeline, NumericStep, Pipeline, Remainder,
    };
    pub use mlkit_preprocessing::{
        CategoricalImputeStrategy, CategoricalImputer, ElementwiseOp, FittedRFE,
        FunctionTransformer, HandleUnknown, ImputeStrategy, MinMaxScaler, OneHotEncoder,
        OrdinalEncoder, RFE, RobustScaler, ScoreFunc, SelectKBest, SimpleImputer, StandardScaler,
        VarianceThreshold,
    };

    #[cfg(feature = "linfa")]
    pub use mlkit_adapters::{FittedLinfaEstimator, LinfaEstimator};
    #[cfg(feature = "perpetual")]
    pub use mlkit_adapters::{
        FittedPerpetualClassifier, FittedPerpetualRegressor, PerpetualClassifier,
        PerpetualRegressor,
    };
}
