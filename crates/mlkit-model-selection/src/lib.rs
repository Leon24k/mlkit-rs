//! Model selection utilities: data splitters, cross-validation, metrics,
//! [`GridSearchCV`], and [`RandomizedSearchCV`].

pub mod cv;
pub mod metrics;
pub mod search;
pub mod split;

pub use cv::{CrossValidateResult, CvSummary, cross_val_score, cross_validate};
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
