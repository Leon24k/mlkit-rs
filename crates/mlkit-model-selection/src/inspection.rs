//! Model inspection: [`permutation_importance`] and cross-validated recursive feature
//! elimination ([`RFECV`]).

use mlkit_core::{FeatureImportances, Fit, MlError, Predict, Result, TargetSet};
use mlkit_preprocessing::{FittedRFE, RFE};
use ndarray::{Array1, Array2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cv::CvSummary;
use crate::split::Split;

/// Output of [`permutation_importance`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PermutationImportance {
    /// Mean score drop per feature.
    pub importances_mean: Array1<f64>,
    /// Standard deviation of the score drop per feature.
    pub importances_std: Array1<f64>,
    /// Raw score drops, shape `(n_features, n_repeats)`.
    pub importances: Array2<f64>,
}

/// Model-agnostic permutation feature importance (`sklearn.inspection.permutation_importance`).
///
/// For each feature, shuffles that column `n_repeats` times and records
/// `baseline_score - permuted_score` (higher = more important; `scorer` must be
/// "greater is better"). Features are evaluated in parallel.
pub fn permutation_importance<M, Y, S>(
    model: &M,
    x: &Array2<f64>,
    y: &Y,
    scorer: S,
    n_repeats: usize,
    seed: u64,
) -> Result<PermutationImportance>
where
    M: Predict<Array2<f64>, Output = Y> + Sync,
    Y: Sync,
    S: Fn(&Y, &Y) -> Result<f64> + Sync,
{
    if n_repeats == 0 {
        return Err(MlError::invalid_param("n_repeats", "must be >= 1"));
    }
    let (n, n_features) = x.dim();
    if n < 2 || n_features == 0 {
        return Err(MlError::EmptyInput(
            "permutation_importance needs >= 2 rows and >= 1 feature".to_owned(),
        ));
    }
    let baseline = scorer(y, &model.predict(x)?)?;
    let rows: Vec<Vec<f64>> = (0..n_features)
        .into_par_iter()
        .map(|j| {
            let mut xp = x.clone();
            let original = x.column(j).to_vec();
            (0..n_repeats)
                .map(|r| {
                    let mut rng = ChaCha8Rng::seed_from_u64(
                        seed ^ ((j as u64) << 32 | r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    );
                    let mut col = original.clone();
                    for i in (1..n).rev() {
                        col.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
                    }
                    xp.column_mut(j).assign(&Array1::from_vec(col));
                    Ok(baseline - scorer(y, &model.predict(&xp)?)?)
                })
                .collect()
        })
        .collect::<Result<_>>()?;
    let importances = Array2::from_shape_fn((n_features, n_repeats), |(j, r)| rows[j][r]);
    let importances_mean = importances
        .mean_axis(ndarray::Axis(1))
        .expect("n_repeats >= 1");
    let importances_std = importances.std_axis(ndarray::Axis(1), 0.0);
    Ok(PermutationImportance {
        importances_mean,
        importances_std,
        importances,
    })
}

/// Recursive feature elimination with cross-validated selection of the feature count
/// (`sklearn.feature_selection.RFECV`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RFECV<E> {
    estimator: E,
    step: usize,
    min_features_to_select: usize,
}

/// Output of [`RFECV::fit`].
#[derive(Debug, Clone)]
pub struct RfecvResult<F> {
    /// Chosen number of features (best mean CV score; ties prefer fewer features).
    pub n_features: usize,
    /// `(n_features, cv summary)` for every evaluated feature count, ascending.
    pub cv_scores: Vec<(usize, CvSummary)>,
    /// [`RFE`] refitted on the full data with `n_features`.
    pub selector: FittedRFE<F>,
}

impl<E> RFECV<E> {
    /// Eliminate one feature per round, down to at least one feature.
    pub fn new(estimator: E) -> Self {
        Self {
            estimator,
            step: 1,
            min_features_to_select: 1,
        }
    }

    /// Features removed per elimination round (default `1`).
    pub fn step(mut self, step: usize) -> Self {
        self.step = step;
        self
    }

    /// Smallest feature count considered (default `1`).
    pub fn min_features_to_select(mut self, n: usize) -> Self {
        self.min_features_to_select = n;
        self
    }

    /// Run the elimination path on each fold in parallel, pick the best feature count,
    /// and refit [`RFE`] on all of `(x, y)`.
    pub fn fit<Y, S>(
        &self,
        x: &Array2<f64>,
        y: &Y,
        splits: &[Split],
        scorer: S,
    ) -> Result<RfecvResult<E::Fitted>>
    where
        E: Fit<Array2<f64>, Y> + Clone + Sync,
        E::Fitted: FeatureImportances + Predict<Array2<f64>, Output = Y>,
        Y: TargetSet + Sync,
        S: Fn(&Y, &Y) -> Result<f64> + Sync,
    {
        let n = x.ncols();
        if self.step == 0 {
            return Err(MlError::invalid_param("step", "must be >= 1"));
        }
        if self.min_features_to_select == 0 || self.min_features_to_select > n {
            return Err(MlError::invalid_param(
                "min_features_to_select",
                format!("must be in [1, {n}]"),
            ));
        }
        if splits.is_empty() {
            return Err(MlError::InvalidSplit("splits cannot be empty".to_owned()));
        }
        // fold_scores[f][c] = score of fold f at the c-th count of the path (n, n - step, ...).
        let fold_scores: Vec<Vec<f64>> = splits
            .par_iter()
            .map(|s| self.fold_path(x, y, s, &scorer))
            .collect::<Result<_>>()?;

        let mut cv_scores = Vec::new();
        let mut count = n;
        for c in 0..fold_scores[0].len() {
            let summary = CvSummary::from_scores(fold_scores.iter().map(|f| f[c]).collect())?;
            cv_scores.push((count, summary));
            count = count
                .saturating_sub(self.step)
                .max(self.min_features_to_select);
        }
        cv_scores.reverse();
        let n_features = cv_scores
            .iter()
            .max_by(|a, b| a.1.mean.total_cmp(&b.1.mean).then(b.0.cmp(&a.0)))
            .map(|(k, _)| *k)
            .expect("path is non-empty");
        let selector = RFE::new(self.estimator.clone(), n_features)
            .step(self.step)
            .fit(x, y)?;
        Ok(RfecvResult {
            n_features,
            cv_scores,
            selector,
        })
    }

    fn fold_path<Y, S>(&self, x: &Array2<f64>, y: &Y, split: &Split, scorer: &S) -> Result<Vec<f64>>
    where
        E: Fit<Array2<f64>, Y>,
        E::Fitted: FeatureImportances + Predict<Array2<f64>, Output = Y>,
        Y: TargetSet,
        S: Fn(&Y, &Y) -> Result<f64>,
    {
        let (y_tr, y_te) = (
            y.select_indices(&split.train)?,
            y.select_indices(&split.test)?,
        );
        let x_tr = x.select(ndarray::Axis(0), &split.train);
        let x_te = x.select(ndarray::Axis(0), &split.test);
        let mut remaining: Vec<usize> = (0..x.ncols()).collect();
        let mut scores = Vec::new();
        loop {
            let fitted = self
                .estimator
                .fit(&x_tr.select(ndarray::Axis(1), &remaining), &y_tr)?;
            let pred = fitted.predict(&x_te.select(ndarray::Axis(1), &remaining))?;
            scores.push(scorer(&y_te, &pred)?);
            if remaining.len() <= self.min_features_to_select {
                return Ok(scores);
            }
            let imp = fitted.importance_scores();
            let n_drop = self.step.min(remaining.len() - self.min_features_to_select);
            let mut order: Vec<usize> = (0..remaining.len()).collect();
            order.sort_by(|&a, &b| imp[a].total_cmp(&imp[b]).then(b.cmp(&a)));
            let mut drop: Vec<usize> = order[..n_drop].iter().map(|&k| remaining[k]).collect();
            drop.sort_unstable();
            remaining.retain(|f| drop.binary_search(f).is_err());
        }
    }
}
