//! Parallel, leak-free cross-validation evaluation ([`cross_val_score`], [`cross_validate`]).

use mlkit_core::{Fit, MlError, Predict, Result, SampleSet, TargetSet};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::split::Split;

/// Summary of cross-validation scores across all folds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CvSummary {
    /// Per-fold validation scores in split order.
    pub fold_scores: Vec<f64>,
    /// Arithmetic mean of `fold_scores`.
    pub mean: f64,
    /// Population standard deviation of `fold_scores`.
    pub std: f64,
}

impl CvSummary {
    /// Compute mean and standard deviation from fold scores.
    pub fn from_scores(fold_scores: Vec<f64>) -> Result<Self> {
        if fold_scores.is_empty() {
            return Err(MlError::InvalidSplit(
                "cross-validation produced zero folds".to_owned(),
            ));
        }
        let n = fold_scores.len() as f64;
        let mean = fold_scores.iter().sum::<f64>() / n;
        let var = fold_scores.iter().map(|&s| (s - mean).powi(2)).sum::<f64>() / n;
        Ok(Self {
            fold_scores,
            mean,
            std: var.sqrt(),
        })
    }
}

/// Evaluate an estimator or entire pipeline across `splits` in parallel via `rayon`.
///
/// Each fold fits the estimator strictly on `split.train` and evaluates on `split.test`,
/// ensuring zero preprocessing data leakage.
pub fn cross_val_score<X, Y, E, S>(
    estimator: &E,
    x: &X,
    y: &Y,
    splits: &[Split],
    scorer: S,
) -> Result<CvSummary>
where
    X: SampleSet + Sync,
    Y: TargetSet + Sync,
    E: Fit<X, Y> + Sync,
    E::Fitted: Predict<X, Output = Y>,
    S: Fn(&Y, &Y) -> Result<f64> + Sync,
{
    if splits.is_empty() {
        return Err(MlError::InvalidSplit(
            "splits slice cannot be empty".to_owned(),
        ));
    }
    if x.n_samples() != y.len() {
        return Err(MlError::ShapeMismatch(format!(
            "X has {} samples but y has {}",
            x.n_samples(),
            y.len()
        )));
    }

    let scores: Result<Vec<f64>> = splits
        .par_iter()
        .map(|split| {
            let x_train = x.select_rows(&split.train)?;
            let y_train = y.select_indices(&split.train)?;
            let x_test = x.select_rows(&split.test)?;
            let y_test = y.select_indices(&split.test)?;

            let fitted = estimator.fit(&x_train, &y_train)?;
            let preds = fitted.predict(&x_test)?;
            scorer(&y_test, &preds)
        })
        .collect();

    CvSummary::from_scores(scores?)
}

/// Detailed cross-validation output containing both train and validation fold scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossValidateResult {
    /// Validation scores across folds.
    pub test_scores: CvSummary,
    /// Optional training scores across folds (useful for diagnosing overfitting).
    pub train_scores: Option<CvSummary>,
}

/// Evaluate an estimator across folds, optionally computing training scores as well.
pub fn cross_validate<X, Y, E, S>(
    estimator: &E,
    x: &X,
    y: &Y,
    splits: &[Split],
    scorer: S,
    return_train_score: bool,
) -> Result<CrossValidateResult>
where
    X: SampleSet + Sync,
    Y: TargetSet + Sync,
    E: Fit<X, Y> + Sync,
    E::Fitted: Predict<X, Output = Y>,
    S: Fn(&Y, &Y) -> Result<f64> + Sync,
{
    if splits.is_empty() {
        return Err(MlError::InvalidSplit(
            "splits slice cannot be empty".to_owned(),
        ));
    }

    let fold_pairs: Result<Vec<(f64, Option<f64>)>> = splits
        .par_iter()
        .map(|split| {
            let x_train = x.select_rows(&split.train)?;
            let y_train = y.select_indices(&split.train)?;
            let x_test = x.select_rows(&split.test)?;
            let y_test = y.select_indices(&split.test)?;

            let fitted = estimator.fit(&x_train, &y_train)?;
            let test_pred = fitted.predict(&x_test)?;
            let test_score = scorer(&y_test, &test_pred)?;

            let train_score = if return_train_score {
                let train_pred = fitted.predict(&x_train)?;
                Some(scorer(&y_train, &train_pred)?)
            } else {
                None
            };
            Ok((test_score, train_score))
        })
        .collect();

    let pairs = fold_pairs?;
    let test_vec: Vec<f64> = pairs.iter().map(|(t, _)| *t).collect();
    let train_summary = if return_train_score {
        let train_vec: Vec<f64> = pairs.iter().filter_map(|(_, tr)| *tr).collect();
        Some(CvSummary::from_scores(train_vec)?)
    } else {
        None
    };

    Ok(CrossValidateResult {
        test_scores: CvSummary::from_scores(test_vec)?,
        train_scores: train_summary,
    })
}

/// Nested cross-validation: an unbiased estimate of a *tuned* model's performance.
///
/// For every outer split, `tune` receives only the outer-training rows (run any
/// search with its own inner CV there) and returns a fitted model, which is then
/// scored on the untouched outer-test rows. Outer folds run in parallel.
///
/// ```ignore
/// let summary = nested_cross_val_score(&x, &y, &outer, |x_tr, y_tr| {
///     let inner = KFold::new(3).split(x_tr.nrows())?;
///     GridSearchCV::new(factory).param_grid(grid.clone())
///         .fit(x_tr, y_tr, &inner, scorer)?
///         .best_estimator
///         .ok_or_else(|| MlError::EmptyInput("no refit".into()))
/// }, scorer)?;
/// ```
pub fn nested_cross_val_score<X, Y, M, T, S>(
    x: &X,
    y: &Y,
    outer_splits: &[Split],
    tune: T,
    scorer: S,
) -> Result<CvSummary>
where
    X: SampleSet + Sync,
    Y: TargetSet + Sync,
    M: Predict<X, Output = Y>,
    T: Fn(&X, &Y) -> Result<M> + Sync,
    S: Fn(&Y, &Y) -> Result<f64> + Sync,
{
    if outer_splits.is_empty() {
        return Err(MlError::InvalidSplit(
            "outer splits cannot be empty".to_owned(),
        ));
    }
    let scores: Result<Vec<f64>> = outer_splits
        .par_iter()
        .map(|split| {
            let model = tune(
                &x.select_rows(&split.train)?,
                &y.select_indices(&split.train)?,
            )?;
            let preds = model.predict(&x.select_rows(&split.test)?)?;
            scorer(&y.select_indices(&split.test)?, &preds)
        })
        .collect();
    CvSummary::from_scores(scores?)
}
