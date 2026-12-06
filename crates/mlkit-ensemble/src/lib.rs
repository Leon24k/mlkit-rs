//! Pure-Rust estimators with zero C/BLAS dependencies:
//! - Linear models (`faer`-backed): [`RidgeRegression`], [`LogisticRegression`]
//! - CART trees: [`DecisionTreeRegressor`], [`DecisionTreeClassifier`]
//! - Parallel ensembles: [`RandomForestRegressor`], [`RandomForestClassifier`]
//! - Native Gradient Boosting: [`GradientBoostingRegressor`], [`GradientBoostingClassifier`]
//! - Histogram Gradient Boosting (leaf-wise, native missing values, L1/L2):
//!   [`HistGradientBoostingRegressor`], [`HistGradientBoostingClassifier`]

pub mod gbm;
pub mod hist_gbm;
pub mod linear;
pub mod random_forest;
pub mod tree;

pub use gbm::{
    FittedGradientBoostingClassifier, FittedGradientBoostingRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, RegressionLoss,
};
pub use hist_gbm::{
    FittedHistGradientBoostingClassifier, FittedHistGradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
};
pub use linear::{
    FittedLogisticRegression, FittedRidgeRegression, LogisticRegression, RidgeRegression,
};
pub use random_forest::{
    FittedRandomForestClassifier, FittedRandomForestRegressor, RandomForestClassifier,
    RandomForestRegressor,
};
pub use tree::{
    ClassificationCriterion, DecisionTreeClassifier, DecisionTreeRegressor,
    FittedDecisionTreeClassifier, FittedDecisionTreeRegressor, MaxFeatures,
};
