//! Feature selection transformers: [`VarianceThreshold`], [`SelectKBest`], and
//! recursive feature elimination ([`RFE`]).

use std::collections::BTreeMap;

use mlkit_core::{
    FeatureImportances, Fit, MlError, Predict, PredictOne, PredictProba, Result, Transform,
    TransformOne,
};
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

use crate::scaler::validate_ncols;

/// Removes all low-variance features whose variance does not exceed `threshold`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VarianceThreshold {
    threshold: f64,
}

impl Default for VarianceThreshold {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl VarianceThreshold {
    /// Create a [`VarianceThreshold`] dropping features with `variance <= threshold`.
    pub fn new(threshold: f64) -> Self {
        Self { threshold }
    }
}

/// Fitted state of [`VarianceThreshold`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedVarianceThreshold {
    n_input_features: usize,
    variances: Vec<f64>,
    selected_indices: Vec<usize>,
}

impl FittedVarianceThreshold {
    /// Indices of retained feature columns.
    pub fn selected_indices(&self) -> &[usize] {
        &self.selected_indices
    }

    /// Variance computed for each input feature during fitting.
    pub fn variances(&self) -> &[f64] {
        &self.variances
    }
}

impl Fit<Array2<f64>> for VarianceThreshold {
    type Fitted = FittedVarianceThreshold;

    fn fit(&self, x: &Array2<f64>, _y: &()) -> Result<Self::Fitted> {
        if self.threshold < 0.0 || !self.threshold.is_finite() {
            return Err(MlError::invalid_param(
                "threshold",
                "variance threshold must be finite and >= 0.0",
            ));
        }
        let (n_rows, n_cols) = x.dim();
        if n_rows == 0 || n_cols == 0 {
            return Err(MlError::EmptyInput(
                "VarianceThreshold requires non-empty input matrix".to_owned(),
            ));
        }

        let mut variances = Vec::with_capacity(n_cols);
        let mut selected_indices = Vec::new();

        for c in 0..n_cols {
            let mut sum = 0.0;
            let mut count = 0usize;
            for r in 0..n_rows {
                let v = x[(r, c)];
                if v.is_finite() {
                    sum += v;
                    count += 1;
                }
            }
            if count == 0 {
                return Err(MlError::InvalidData(format!(
                    "column {c} has no finite values"
                )));
            }
            let mean = sum / count as f64;
            let mut var_sum = 0.0;
            for r in 0..n_rows {
                let v = x[(r, c)];
                if v.is_finite() {
                    let d = v - mean;
                    var_sum += d * d;
                }
            }
            let var = var_sum / count as f64;
            variances.push(var);
            if var > self.threshold {
                selected_indices.push(c);
            }
        }

        if selected_indices.is_empty() {
            return Err(MlError::InvalidData(
                "no features passed VarianceThreshold".to_owned(),
            ));
        }

        Ok(FittedVarianceThreshold {
            n_input_features: n_cols,
            variances,
            selected_indices,
        })
    }
}

impl Transform<Array2<f64>> for FittedVarianceThreshold {
    type Output = Array2<f64>;

    fn transform(&self, x: &Array2<f64>) -> Result<Self::Output> {
        validate_ncols(x.ncols(), self.n_input_features, "VarianceThreshold")?;
        Ok(select_columns(x, &self.selected_indices))
    }
}

impl TransformOne<[f64]> for FittedVarianceThreshold {
    type Output = Vec<f64>;

    fn transform_one(&self, row: &[f64]) -> Result<Self::Output> {
        validate_ncols(row.len(), self.n_input_features, "VarianceThreshold")?;
        Ok(self.selected_indices.iter().map(|&i| row[i]).collect())
    }
}

/// Univariate feature scoring statistic for [`SelectKBest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ScoreFunc {
    /// One-way ANOVA F-statistic for classification targets (`Array1<usize>`).
    AnovaF,
    /// Univariate linear F-statistic derived from Pearson correlation for regression (`Array1<f64>`).
    PearsonF,
}

/// Selects the top `k` features according to a univariate statistical score.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectKBest {
    k: usize,
    score_func: ScoreFunc,
}

impl SelectKBest {
    /// Create a [`SelectKBest`] selector retaining the highest-scoring `k` features.
    pub fn new(k: usize, score_func: ScoreFunc) -> Self {
        Self { k, score_func }
    }
}

/// Fitted state of [`SelectKBest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedSelectKBest {
    n_input_features: usize,
    scores: Vec<f64>,
    selected_indices: Vec<usize>,
}

impl FittedSelectKBest {
    /// Univariate scores computed for each input feature.
    pub fn scores(&self) -> &[f64] {
        &self.scores
    }

    /// Indices of the selected `k` features (preserved in original column order).
    pub fn selected_indices(&self) -> &[usize] {
        &self.selected_indices
    }
}

impl Fit<Array2<f64>, Array1<usize>> for SelectKBest {
    type Fitted = FittedSelectKBest;

    fn fit(&self, x: &Array2<f64>, y: &Array1<usize>) -> Result<Self::Fitted> {
        if self.score_func != ScoreFunc::AnovaF {
            return Err(MlError::invalid_param(
                "score_func",
                "classification targets require ScoreFunc::AnovaF",
            ));
        }
        let (n_rows, n_cols) = x.dim();
        if n_rows == 0 || n_cols == 0 {
            return Err(MlError::EmptyInput(
                "SelectKBest requires non-empty input matrix".to_owned(),
            ));
        }
        if y.len() != n_rows {
            return Err(MlError::ShapeMismatch(format!(
                "X has {n_rows} rows but y has {} entries",
                y.len()
            )));
        }
        if self.k == 0 || self.k > n_cols {
            return Err(MlError::invalid_param(
                "k",
                format!("k ({}) must be in 1..={n_cols}", self.k),
            ));
        }

        let mut class_indices: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &cls) in y.iter().enumerate() {
            class_indices.entry(cls).or_default().push(i);
        }
        let n_classes = class_indices.len();
        if n_classes < 2 {
            return Err(MlError::InvalidData(
                "AnovaF requires at least 2 distinct target classes".to_owned(),
            ));
        }

        let mut scores = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            let grand_mean = x.column(c).iter().sum::<f64>() / n_rows as f64;
            let mut ss_between = 0.0;
            let mut ss_within = 0.0;

            for indices in class_indices.values() {
                let n_k = indices.len() as f64;
                let mean_k = indices.iter().map(|&r| x[(r, c)]).sum::<f64>() / n_k;
                let diff = mean_k - grand_mean;
                ss_between += n_k * diff * diff;
                for &r in indices {
                    let dw = x[(r, c)] - mean_k;
                    ss_within += dw * dw;
                }
            }

            let df_between = (n_classes - 1) as f64;
            let df_within = (n_rows - n_classes).max(1) as f64;
            let ms_between = ss_between / df_between;
            let ms_within = ss_within / df_within;
            let f_stat = if ms_within > 1e-15 {
                ms_between / ms_within
            } else if ms_between > 1e-15 {
                f64::INFINITY
            } else {
                0.0
            };
            scores.push(f_stat);
        }

        let selected_indices = top_k_indices(&scores, self.k);
        Ok(FittedSelectKBest {
            n_input_features: n_cols,
            scores,
            selected_indices,
        })
    }
}

impl Fit<Array2<f64>, Array1<f64>> for SelectKBest {
    type Fitted = FittedSelectKBest;

    fn fit(&self, x: &Array2<f64>, y: &Array1<f64>) -> Result<Self::Fitted> {
        if self.score_func != ScoreFunc::PearsonF {
            return Err(MlError::invalid_param(
                "score_func",
                "regression targets require ScoreFunc::PearsonF",
            ));
        }
        let (n_rows, n_cols) = x.dim();
        if n_rows < 3 || n_cols == 0 {
            return Err(MlError::EmptyInput(
                "SelectKBest (PearsonF) requires at least 3 rows and 1 column".to_owned(),
            ));
        }
        if y.len() != n_rows {
            return Err(MlError::ShapeMismatch(format!(
                "X has {n_rows} rows but y has {} entries",
                y.len()
            )));
        }
        if self.k == 0 || self.k > n_cols {
            return Err(MlError::invalid_param(
                "k",
                format!("k ({}) must be in 1..={n_cols}", self.k),
            ));
        }

        let y_mean = y.iter().sum::<f64>() / n_rows as f64;
        let y_ss: f64 = y.iter().map(|&v| (v - y_mean).powi(2)).sum();

        let mut scores = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            let x_mean = x.column(c).iter().sum::<f64>() / n_rows as f64;
            let mut cov = 0.0;
            let mut x_ss = 0.0;
            for r in 0..n_rows {
                let dx = x[(r, c)] - x_mean;
                let dy = y[r] - y_mean;
                cov += dx * dy;
                x_ss += dx * dx;
            }
            let denom = (x_ss * y_ss).sqrt();
            let r = if denom > 1e-15 {
                (cov / denom).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let r2 = r * r;
            let f_stat = if (1.0 - r2) > 1e-15 {
                (r2 / (1.0 - r2)) * (n_rows - 2) as f64
            } else {
                f64::INFINITY
            };
            scores.push(f_stat);
        }

        let selected_indices = top_k_indices(&scores, self.k);
        Ok(FittedSelectKBest {
            n_input_features: n_cols,
            scores,
            selected_indices,
        })
    }
}

impl Transform<Array2<f64>> for FittedSelectKBest {
    type Output = Array2<f64>;

    fn transform(&self, x: &Array2<f64>) -> Result<Self::Output> {
        validate_ncols(x.ncols(), self.n_input_features, "SelectKBest")?;
        Ok(select_columns(x, &self.selected_indices))
    }
}

impl TransformOne<[f64]> for FittedSelectKBest {
    type Output = Vec<f64>;

    fn transform_one(&self, row: &[f64]) -> Result<Self::Output> {
        validate_ncols(row.len(), self.n_input_features, "SelectKBest")?;
        Ok(self.selected_indices.iter().map(|&i| row[i]).collect())
    }
}

// ---------------------------------------------------------------------------
// Recursive Feature Elimination
// ---------------------------------------------------------------------------

/// Recursive feature elimination (`sklearn.feature_selection.RFE`).
///
/// Repeatedly fits `estimator`, drops the `step` features with the lowest
/// [`FeatureImportances::importance_scores`], and stops at `n_features_to_select`.
/// The fitted selector both transforms (column subset) and predicts (with the
/// estimator refitted on the surviving features).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RFE<E> {
    estimator: E,
    n_features_to_select: usize,
    step: usize,
}

impl<E> RFE<E> {
    /// Keep `n_features_to_select` features, removing one per round.
    pub fn new(estimator: E, n_features_to_select: usize) -> Self {
        Self {
            estimator,
            n_features_to_select,
            step: 1,
        }
    }

    /// Features removed per elimination round (default `1`).
    pub fn step(mut self, step: usize) -> Self {
        self.step = step;
        self
    }
}

/// Fitted state of [`RFE`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedRFE<F> {
    n_input_features: usize,
    selected_indices: Vec<usize>,
    ranking: Vec<usize>,
    estimator: F,
}

impl<F> FittedRFE<F> {
    /// Indices of the retained feature columns (ascending).
    pub fn selected_indices(&self) -> &[usize] {
        &self.selected_indices
    }

    /// `sklearn`-style ranking per input feature: `1` = selected, larger = eliminated earlier.
    pub fn ranking(&self) -> &[usize] {
        &self.ranking
    }

    /// Estimator refitted on the selected features.
    pub fn estimator(&self) -> &F {
        &self.estimator
    }
}

impl<E, Y> Fit<Array2<f64>, Y> for RFE<E>
where
    Y: ?Sized,
    E: Fit<Array2<f64>, Y>,
    E::Fitted: FeatureImportances,
{
    type Fitted = FittedRFE<E::Fitted>;

    fn fit(&self, x: &Array2<f64>, y: &Y) -> Result<Self::Fitted> {
        let n = x.ncols();
        if self.n_features_to_select == 0 || self.n_features_to_select > n {
            return Err(MlError::invalid_param(
                "n_features_to_select",
                format!("must be in [1, {n}]"),
            ));
        }
        if self.step == 0 {
            return Err(MlError::invalid_param("step", "must be >= 1"));
        }
        let mut remaining: Vec<usize> = (0..n).collect();
        let mut ranking = vec![1usize; n];
        let mut eliminated_rounds: Vec<Vec<usize>> = Vec::new();
        let mut fitted = self.estimator.fit(&select_columns(x, &remaining), y)?;
        while remaining.len() > self.n_features_to_select {
            let scores = fitted.importance_scores();
            if scores.len() != remaining.len() {
                return Err(MlError::ShapeMismatch(format!(
                    "estimator reported {} importances for {} features",
                    scores.len(),
                    remaining.len()
                )));
            }
            let n_drop = self.step.min(remaining.len() - self.n_features_to_select);
            let mut order: Vec<usize> = (0..remaining.len()).collect();
            order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(b.cmp(&a)));
            let mut drop: Vec<usize> = order[..n_drop].iter().map(|&k| remaining[k]).collect();
            drop.sort_unstable();
            remaining.retain(|f| drop.binary_search(f).is_err());
            eliminated_rounds.push(drop);
            fitted = self.estimator.fit(&select_columns(x, &remaining), y)?;
        }
        for (round, features) in eliminated_rounds.iter().rev().enumerate() {
            for &f in features {
                ranking[f] = round + 2;
            }
        }
        Ok(FittedRFE {
            n_input_features: n,
            selected_indices: remaining,
            ranking,
            estimator: fitted,
        })
    }
}

impl<F> Transform<Array2<f64>> for FittedRFE<F> {
    type Output = Array2<f64>;

    fn transform(&self, x: &Array2<f64>) -> Result<Self::Output> {
        validate_ncols(x.ncols(), self.n_input_features, "RFE")?;
        Ok(select_columns(x, &self.selected_indices))
    }
}

impl<F> TransformOne<[f64]> for FittedRFE<F> {
    type Output = Vec<f64>;

    fn transform_one(&self, row: &[f64]) -> Result<Self::Output> {
        validate_ncols(row.len(), self.n_input_features, "RFE")?;
        Ok(self.selected_indices.iter().map(|&i| row[i]).collect())
    }
}

impl<F: Predict<Array2<f64>>> Predict<Array2<f64>> for FittedRFE<F> {
    type Output = F::Output;

    fn predict(&self, x: &Array2<f64>) -> Result<Self::Output> {
        self.estimator.predict(&self.transform(x)?)
    }
}

impl<F: PredictProba<Array2<f64>>> PredictProba<Array2<f64>> for FittedRFE<F> {
    fn predict_proba(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        self.estimator.predict_proba(&self.transform(x)?)
    }
}

impl<F: PredictOne<[f64]>> PredictOne<[f64]> for FittedRFE<F> {
    type Output = F::Output;

    fn predict_one(&self, row: &[f64]) -> Result<Self::Output> {
        self.estimator.predict_one(&self.transform_one(row)?)
    }
}

fn top_k_indices(scores: &[f64], k: usize) -> Vec<usize> {
    let mut ranked: Vec<(usize, f64)> = scores.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut selected: Vec<usize> = ranked.into_iter().take(k).map(|(idx, _)| idx).collect();
    selected.sort_unstable();
    selected
}

fn select_columns(x: &Array2<f64>, indices: &[usize]) -> Array2<f64> {
    let n_rows = x.nrows();
    let n_out = indices.len();
    let mut data = Vec::with_capacity(n_rows * n_out);
    for r in 0..n_rows {
        for &c in indices {
            data.push(x[(r, c)]);
        }
    }
    Array2::from_shape_vec((n_rows, n_out), data).expect("valid shape")
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlkit_core::FitTransform;
    use ndarray::array;

    /// Mock estimator: importance of each column = its first-row value.
    struct FirstRow;
    struct FittedFirstRow(Vec<f64>);
    impl Fit<Array2<f64>> for FirstRow {
        type Fitted = FittedFirstRow;
        fn fit(&self, x: &Array2<f64>, _y: &()) -> Result<FittedFirstRow> {
            Ok(FittedFirstRow(x.row(0).to_vec()))
        }
    }
    impl FeatureImportances for FittedFirstRow {
        fn importance_scores(&self) -> Vec<f64> {
            self.0.clone()
        }
    }

    #[test]
    fn rfe_ranks_by_elimination_round() {
        let x = array![[5.0, 1.0, 4.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0, 0.0]];
        let fitted = RFE::new(FirstRow, 2).step(2).fit(&x, &()).unwrap();
        assert_eq!(fitted.selected_indices(), &[0, 2]);
        // Round 1 drops columns 1 and 3 (scores 1, 2); round 2 drops column 4.
        assert_eq!(fitted.ranking(), &[1, 3, 1, 3, 2]);
        assert_eq!(
            fitted.transform_one(&[9.0, 8.0, 7.0, 6.0, 5.0]).unwrap(),
            vec![9.0, 7.0]
        );
        assert!(RFE::new(FirstRow, 2).step(0).fit(&x, &()).is_err());
    }

    #[test]
    fn variance_threshold_drops_constant_column() {
        let x = array![[1.0, 5.0, 2.0], [2.0, 5.0, 4.0], [3.0, 5.0, 6.0]];
        let (fitted, out) = VarianceThreshold::new(0.0).fit_transform(&x, &()).unwrap();
        assert_eq!(fitted.selected_indices(), &[0, 2]);
        assert_eq!(out.ncols(), 2);
    }

    #[test]
    fn select_k_best_regression_picks_informative_column() {
        let x = array![
            [1.0, 0.5, 10.0],
            [2.0, 0.4, 20.0],
            [3.0, 0.6, 30.0],
            [4.0, 0.5, 40.0],
            [5.0, 0.4, 50.0]
        ];
        let y = array![10.1, 19.9, 30.2, 39.8, 50.1];
        let (fitted, out) = SelectKBest::new(2, ScoreFunc::PearsonF)
            .fit_transform(&x, &y)
            .unwrap();
        assert_eq!(fitted.selected_indices(), &[0, 2]);
        assert_eq!(out.ncols(), 2);
    }

    #[test]
    fn select_k_best_classification_picks_separating_column() {
        let x = array![
            [0.0, 1.0],
            [0.1, 1.1],
            [0.2, 0.9],
            [10.0, 1.0],
            [10.1, 1.1],
            [9.9, 0.9]
        ];
        let y = array![0usize, 0, 0, 1, 1, 1];
        let fitted = SelectKBest::new(1, ScoreFunc::AnovaF).fit(&x, &y).unwrap();
        assert_eq!(fitted.selected_indices(), &[0]);
    }
}
