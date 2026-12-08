//! Native pure-Rust Gradient Boosted Decision Trees:
//! [`GradientBoostingRegressor`] and [`GradientBoostingClassifier`].
//!
//! Features:
//! - Squared error and Huber losses for regression
//! - Binary log-loss and K-class softmax cross-entropy with Newton-Raphson leaf updates
//! - Stochastic subsampling (`subsample`), shrinkage (`learning_rate`), `max_depth`,
//!   and optional validation early stopping
//! - Zero-overhead `predict_one(&[f64])` and `serde` serialization

use std::collections::BTreeSet;

use mlkit_core::{FeatureImportances, Fit, MlError, Predict, PredictOne, PredictProba, Result};
use ndarray::{Array1, Array2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::linear::sigmoid;
use crate::tree::{DecisionTreeRegressor, FittedDecisionTreeRegressor, MaxFeatures, RegNode};

/// Loss function minimized by [`GradientBoostingRegressor`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RegressionLoss {
    /// Least squares loss $\frac{1}{2}(y - \hat{y})^2$.
    #[default]
    SquaredError,
    /// Outlier-robust Huber loss with transition threshold `delta`.
    Huber {
        /// Residual threshold switching from quadratic to linear penalty.
        delta: f64,
    },
}

/// Native pure-Rust Gradient Boosted Decision Tree Regressor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GradientBoostingRegressor {
    n_estimators: usize,
    learning_rate: f64,
    max_depth: usize,
    min_samples_split: usize,
    min_samples_leaf: usize,
    subsample: f64,
    loss: RegressionLoss,
    early_stopping_rounds: Option<usize>,
    validation_fraction: f64,
    seed: u64,
}

impl Default for GradientBoostingRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl GradientBoostingRegressor {
    /// Create a [`GradientBoostingRegressor`] with sensible defaults (`100` rounds, `lr = 0.1`, `max_depth = 3`).
    pub fn new() -> Self {
        Self {
            n_estimators: 100,
            learning_rate: 0.1,
            max_depth: 3,
            min_samples_split: 2,
            min_samples_leaf: 1,
            subsample: 1.0,
            loss: RegressionLoss::SquaredError,
            early_stopping_rounds: None,
            validation_fraction: 0.1,
            seed: 42,
        }
    }

    /// Number of boosting rounds (trees).
    pub fn n_estimators(mut self, n: usize) -> Self {
        self.n_estimators = n;
        self
    }

    /// Shrinkage factor applied to each tree's contribution.
    pub fn learning_rate(mut self, lr: f64) -> Self {
        self.learning_rate = lr;
        self
    }

    /// Maximum depth of each weak learner tree.
    pub fn max_depth(mut self, depth: usize) -> Self {
        self.max_depth = depth;
        self
    }

    /// Minimum samples required to split an internal node.
    pub fn min_samples_split(mut self, n: usize) -> Self {
        self.min_samples_split = n;
        self
    }

    /// Minimum samples required in each leaf.
    pub fn min_samples_leaf(mut self, n: usize) -> Self {
        self.min_samples_leaf = n;
        self
    }

    /// Fraction of training rows sampled without replacement per round `(0.0, 1.0]`.
    pub fn subsample(mut self, frac: f64) -> Self {
        self.subsample = frac;
        self
    }

    /// Loss function (`SquaredError` or `Huber`).
    pub fn loss(mut self, loss: RegressionLoss) -> Self {
        self.loss = loss;
        self
    }

    /// Enable validation early stopping when loss does not improve for `rounds` iterations.
    pub fn early_stopping(mut self, rounds: usize, validation_fraction: f64) -> Self {
        self.early_stopping_rounds = Some(rounds);
        self.validation_fraction = validation_fraction;
        self
    }

    /// Deterministic RNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Fitted state of [`GradientBoostingRegressor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedGradientBoostingRegressor {
    n_features: usize,
    init_prediction: f64,
    learning_rate: f64,
    trees: Vec<FittedDecisionTreeRegressor>,
    feature_importances: Vec<f64>,
}

impl FittedGradientBoostingRegressor {
    /// Number of boosting iterations retained (may be `< n_estimators` with early stopping).
    pub fn n_estimators_fitted(&self) -> usize {
        self.trees.len()
    }

    /// Normalized feature importances summing to `1.0`.
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    #[inline]
    fn predict_unchecked(&self, row: &[f64]) -> f64 {
        let mut pred = self.init_prediction;
        for tree in &self.trees {
            pred += self.learning_rate * tree.predict_unchecked(row);
        }
        pred
    }
}

impl Fit<Array2<f64>, Array1<f64>> for GradientBoostingRegressor {
    type Fitted = FittedGradientBoostingRegressor;

    fn fit(&self, x: &Array2<f64>, y: &Array1<f64>) -> Result<Self::Fitted> {
        validate_gbm_params(
            self.n_estimators,
            self.learning_rate,
            self.subsample,
            x.nrows(),
            x.ncols(),
            y.len(),
        )?;

        let (n_samples, n_features) = x.dim();
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);

        let (train_idx, val_idx) = if self.early_stopping_rounds.is_some() && n_samples >= 20 {
            split_train_val(n_samples, self.validation_fraction, &mut rng)
        } else {
            ((0..n_samples).collect(), Vec::new())
        };

        let init_prediction = train_idx.iter().map(|&i| y[i]).sum::<f64>() / train_idx.len() as f64;
        let mut preds = vec![init_prediction; n_samples];

        let base_tree = DecisionTreeRegressor {
            max_depth: Some(self.max_depth),
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
            max_features: MaxFeatures::All,
            seed: self.seed,
        };

        let mut trees = Vec::with_capacity(self.n_estimators);
        let mut residuals = vec![0.0; n_samples];
        let mut row_buf = vec![0.0; n_features];

        let mut best_val_loss = f64::INFINITY;
        let mut best_n_trees = 0usize;
        let mut stale_rounds = 0usize;

        for round in 0..self.n_estimators {
            for &i in &train_idx {
                let r = y[i] - preds[i];
                residuals[i] = match self.loss {
                    RegressionLoss::SquaredError => r,
                    RegressionLoss::Huber { delta } => {
                        if r.abs() <= delta {
                            r
                        } else {
                            delta * r.signum()
                        }
                    }
                };
            }

            let round_indices = if self.subsample < 1.0 {
                subsample_without_replacement(&train_idx, self.subsample, &mut rng)
            } else {
                train_idx.clone()
            };

            let tree_seed = self
                .seed
                .wrapping_add((round as u64 + 1).wrapping_mul(0x9E37_79B9));
            let tree = base_tree.fit_indexed(x, &residuals, &round_indices, tree_seed)?;

            for r in 0..n_samples {
                for c in 0..n_features {
                    row_buf[c] = x[(r, c)];
                }
                preds[r] += self.learning_rate * tree.predict_unchecked(&row_buf);
            }
            trees.push(tree);

            if let Some(patience) = self.early_stopping_rounds
                && !val_idx.is_empty()
            {
                let val_loss: f64 = val_idx
                    .iter()
                    .map(|&i| (y[i] - preds[i]).powi(2))
                    .sum::<f64>()
                    / val_idx.len() as f64;
                if val_loss + 1e-7 < best_val_loss {
                    best_val_loss = val_loss;
                    best_n_trees = trees.len();
                    stale_rounds = 0;
                } else {
                    stale_rounds += 1;
                    if stale_rounds >= patience {
                        trees.truncate(best_n_trees.max(1));
                        break;
                    }
                }
            }
        }

        let feature_importances = average_importances(&trees, n_features);

        Ok(FittedGradientBoostingRegressor {
            n_features,
            init_prediction,
            learning_rate: self.learning_rate,
            trees,
            feature_importances,
        })
    }
}

impl Predict<Array2<f64>> for FittedGradientBoostingRegressor {
    type Output = Array1<f64>;

    fn predict(&self, x: &Array2<f64>) -> Result<Self::Output> {
        if x.ncols() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "GradientBoostingRegressor expected {} features, got {}",
                self.n_features,
                x.ncols()
            )));
        }
        let mut out = Array1::<f64>::zeros(x.nrows());
        let mut buf = vec![0.0; self.n_features];
        for r in 0..x.nrows() {
            for c in 0..self.n_features {
                buf[c] = x[(r, c)];
            }
            out[r] = self.predict_unchecked(&buf);
        }
        Ok(out)
    }
}

impl PredictOne<[f64]> for FittedGradientBoostingRegressor {
    type Output = f64;

    fn predict_one(&self, row: &[f64]) -> Result<Self::Output> {
        if row.len() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "GradientBoostingRegressor expected {} features, got {}",
                self.n_features,
                row.len()
            )));
        }
        Ok(self.predict_unchecked(row))
    }
}

// ---------------------------------------------------------------------------
// Native Gradient Boosting Classifier (Binary Log-Loss + Multiclass Softmax)
// ---------------------------------------------------------------------------

/// Native pure-Rust Gradient Boosted Decision Tree Classifier supporting binary
/// log-loss and multiclass softmax cross-entropy with exact Newton leaf updates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GradientBoostingClassifier {
    n_estimators: usize,
    learning_rate: f64,
    max_depth: usize,
    min_samples_split: usize,
    min_samples_leaf: usize,
    subsample: f64,
    early_stopping_rounds: Option<usize>,
    validation_fraction: f64,
    seed: u64,
}

impl Default for GradientBoostingClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl GradientBoostingClassifier {
    /// Create a [`GradientBoostingClassifier`] (`100` rounds, `lr = 0.1`, `max_depth = 3`).
    pub fn new() -> Self {
        Self {
            n_estimators: 100,
            learning_rate: 0.1,
            max_depth: 3,
            min_samples_split: 2,
            min_samples_leaf: 1,
            subsample: 1.0,
            early_stopping_rounds: None,
            validation_fraction: 0.1,
            seed: 42,
        }
    }

    /// Number of boosting rounds.
    pub fn n_estimators(mut self, n: usize) -> Self {
        self.n_estimators = n;
        self
    }

    /// Shrinkage learning rate.
    pub fn learning_rate(mut self, lr: f64) -> Self {
        self.learning_rate = lr;
        self
    }

    /// Maximum depth per weak learner tree.
    pub fn max_depth(mut self, depth: usize) -> Self {
        self.max_depth = depth;
        self
    }

    /// Minimum samples to split an internal node.
    pub fn min_samples_split(mut self, n: usize) -> Self {
        self.min_samples_split = n;
        self
    }

    /// Minimum samples per leaf.
    pub fn min_samples_leaf(mut self, n: usize) -> Self {
        self.min_samples_leaf = n;
        self
    }

    /// Row subsampling fraction per boosting round `(0.0, 1.0]`.
    pub fn subsample(mut self, frac: f64) -> Self {
        self.subsample = frac;
        self
    }

    /// Enable validation early stopping after `rounds` non-improving rounds.
    pub fn early_stopping(mut self, rounds: usize, validation_fraction: f64) -> Self {
        self.early_stopping_rounds = Some(rounds);
        self.validation_fraction = validation_fraction;
        self
    }

    /// Deterministic RNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Fitted state of [`GradientBoostingClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedGradientBoostingClassifier {
    n_features: usize,
    classes: Vec<usize>,
    init_raw: Vec<f64>,
    learning_rate: f64,
    /// `stages[round]` has 1 tree for binary classification or `K` trees for `K`-class softmax.
    stages: Vec<Vec<FittedDecisionTreeRegressor>>,
    feature_importances: Vec<f64>,
}

impl FittedGradientBoostingClassifier {
    /// Sorted unique classes observed during training.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// Number of boosting rounds retained.
    pub fn n_estimators_fitted(&self) -> usize {
        self.stages.len()
    }

    /// Normalized feature importances summing to `1.0`.
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    fn proba_row(&self, row: &[f64]) -> Vec<f64> {
        if self.classes.len() == 2 {
            let mut raw = self.init_raw[0];
            for stage in &self.stages {
                raw += self.learning_rate * stage[0].predict_unchecked(row);
            }
            let p1 = sigmoid(raw);
            vec![1.0 - p1, p1]
        } else {
            let mut raw = self.init_raw.clone();
            for stage in &self.stages {
                for (k, tree) in stage.iter().enumerate() {
                    raw[k] += self.learning_rate * tree.predict_unchecked(row);
                }
            }
            softmax(&raw)
        }
    }
}

impl Fit<Array2<f64>, Array1<usize>> for GradientBoostingClassifier {
    type Fitted = FittedGradientBoostingClassifier;

    fn fit(&self, x: &Array2<f64>, y: &Array1<usize>) -> Result<Self::Fitted> {
        validate_gbm_params(
            self.n_estimators,
            self.learning_rate,
            self.subsample,
            x.nrows(),
            x.ncols(),
            y.len(),
        )?;

        let (n_samples, n_features) = x.dim();
        let classes: Vec<usize> = y
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if classes.len() < 2 {
            return Err(MlError::InvalidData(
                "GradientBoostingClassifier requires at least 2 distinct target classes".to_owned(),
            ));
        }
        let y_enc: Vec<usize> = y
            .iter()
            .map(|c| classes.binary_search(c).expect("class present"))
            .collect();

        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let (train_idx, val_idx) = if self.early_stopping_rounds.is_some() && n_samples >= 20 {
            split_train_val(n_samples, self.validation_fraction, &mut rng)
        } else {
            ((0..n_samples).collect(), Vec::new())
        };

        let base_tree = DecisionTreeRegressor {
            max_depth: Some(self.max_depth),
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
            max_features: MaxFeatures::All,
            seed: self.seed,
        };

        let mut stages: Vec<Vec<FittedDecisionTreeRegressor>> =
            Vec::with_capacity(self.n_estimators);
        let mut row_buf = vec![0.0; n_features];

        let init_raw: Vec<f64> = if classes.len() == 2 {
            let pos = train_idx.iter().filter(|&&i| y_enc[i] == 1).count() as f64;
            let p = (pos / train_idx.len() as f64).clamp(1e-6, 1.0 - 1e-6);
            vec![(p / (1.0 - p)).ln()]
        } else {
            let k = classes.len();
            let mut counts = vec![0.0; k];
            for &i in &train_idx {
                counts[y_enc[i]] += 1.0;
            }
            let total = train_idx.len() as f64;
            counts
                .into_iter()
                .map(|c| (c / total).max(1e-6).ln())
                .collect()
        };

        let mut best_val_loss = f64::INFINITY;
        let mut best_n_stages = 0usize;
        let mut stale_rounds = 0usize;

        if classes.len() == 2 {
            let mut raw = vec![init_raw[0]; n_samples];
            let mut neg_grad = vec![0.0; n_samples];

            for round in 0..self.n_estimators {
                for &i in &train_idx {
                    let p = sigmoid(raw[i]);
                    neg_grad[i] = (y_enc[i] as f64) - p;
                }

                let round_idx = if self.subsample < 1.0 {
                    subsample_without_replacement(&train_idx, self.subsample, &mut rng)
                } else {
                    train_idx.clone()
                };

                let tree_seed = self
                    .seed
                    .wrapping_add((round as u64 + 1).wrapping_mul(0x9E37_79B9));
                let mut tree = base_tree.fit_indexed(x, &neg_grad, &round_idx, tree_seed)?;

                // Exact Newton-Raphson leaf update: sum(y_i - p_i) / sum(p_i * (1 - p_i))
                update_binary_newton_leaves(&mut tree, x, &y_enc, &raw, &round_idx);

                for r in 0..n_samples {
                    for c in 0..n_features {
                        row_buf[c] = x[(r, c)];
                    }
                    raw[r] += self.learning_rate * tree.predict_unchecked(&row_buf);
                }
                stages.push(vec![tree]);

                if let Some(patience) = self.early_stopping_rounds
                    && !val_idx.is_empty()
                {
                    let val_loss: f64 = val_idx
                        .iter()
                        .map(|&i| {
                            let p = sigmoid(raw[i]).clamp(1e-12, 1.0 - 1e-12);
                            if y_enc[i] == 1 {
                                -p.ln()
                            } else {
                                -(1.0 - p).ln()
                            }
                        })
                        .sum::<f64>()
                        / val_idx.len() as f64;
                    if val_loss + 1e-7 < best_val_loss {
                        best_val_loss = val_loss;
                        best_n_stages = stages.len();
                        stale_rounds = 0;
                    } else {
                        stale_rounds += 1;
                        if stale_rounds >= patience {
                            stages.truncate(best_n_stages.max(1));
                            break;
                        }
                    }
                }
            }
        } else {
            let k = classes.len();
            let mut raw = vec![init_raw.clone(); n_samples];
            let mut neg_grad = vec![0.0; n_samples];

            for round in 0..self.n_estimators {
                let probs: Vec<Vec<f64>> = raw.iter().map(|r| softmax(r)).collect();
                let round_idx = if self.subsample < 1.0 {
                    subsample_without_replacement(&train_idx, self.subsample, &mut rng)
                } else {
                    train_idx.clone()
                };

                let mut stage_trees = Vec::with_capacity(k);
                for cls_idx in 0..k {
                    for &i in &train_idx {
                        let target = if y_enc[i] == cls_idx { 1.0 } else { 0.0 };
                        neg_grad[i] = target - probs[i][cls_idx];
                    }
                    let tree_seed = self
                        .seed
                        .wrapping_add(((round * k + cls_idx) as u64 + 1).wrapping_mul(0x9E37_79B9));
                    let mut tree = base_tree.fit_indexed(x, &neg_grad, &round_idx, tree_seed)?;
                    update_multiclass_newton_leaves(
                        &mut tree, x, &y_enc, &probs, cls_idx, k, &round_idx,
                    );
                    stage_trees.push(tree);
                }

                for r in 0..n_samples {
                    for c in 0..n_features {
                        row_buf[c] = x[(r, c)];
                    }
                    for (cls_idx, tree) in stage_trees.iter().enumerate() {
                        raw[r][cls_idx] += self.learning_rate * tree.predict_unchecked(&row_buf);
                    }
                }
                stages.push(stage_trees);

                if let Some(patience) = self.early_stopping_rounds
                    && !val_idx.is_empty()
                {
                    let val_loss: f64 = val_idx
                        .iter()
                        .map(|&i| {
                            let p = softmax(&raw[i])[y_enc[i]].clamp(1e-12, 1.0);
                            -p.ln()
                        })
                        .sum::<f64>()
                        / val_idx.len() as f64;
                    if val_loss + 1e-7 < best_val_loss {
                        best_val_loss = val_loss;
                        best_n_stages = stages.len();
                        stale_rounds = 0;
                    } else {
                        stale_rounds += 1;
                        if stale_rounds >= patience {
                            stages.truncate(best_n_stages.max(1));
                            break;
                        }
                    }
                }
            }
        }

        let all_trees: Vec<&FittedDecisionTreeRegressor> =
            stages.iter().flat_map(|s| s.iter()).collect();
        let feature_importances = average_importances_refs(&all_trees, n_features);

        Ok(FittedGradientBoostingClassifier {
            n_features,
            classes,
            init_raw,
            learning_rate: self.learning_rate,
            stages,
            feature_importances,
        })
    }
}

impl PredictProba<Array2<f64>> for FittedGradientBoostingClassifier {
    fn predict_proba(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        if x.ncols() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "GradientBoostingClassifier expected {} features, got {}",
                self.n_features,
                x.ncols()
            )));
        }
        let mut out = Array2::<f64>::zeros((x.nrows(), self.classes.len()));
        let mut buf = vec![0.0; self.n_features];
        for r in 0..x.nrows() {
            for c in 0..self.n_features {
                buf[c] = x[(r, c)];
            }
            let probs = self.proba_row(&buf);
            for (k, &p) in probs.iter().enumerate() {
                out[(r, k)] = p;
            }
        }
        Ok(out)
    }
}

impl Predict<Array2<f64>> for FittedGradientBoostingClassifier {
    type Output = Array1<usize>;

    fn predict(&self, x: &Array2<f64>) -> Result<Self::Output> {
        let proba = self.predict_proba(x)?;
        let mut out = Array1::<usize>::zeros(x.nrows());
        for r in 0..x.nrows() {
            let best_k = (0..self.classes.len())
                .max_by(|&a, &b| proba[(r, a)].total_cmp(&proba[(r, b)]))
                .unwrap_or(0);
            out[r] = self.classes[best_k];
        }
        Ok(out)
    }
}

impl PredictOne<[f64]> for FittedGradientBoostingClassifier {
    type Output = usize;

    fn predict_one(&self, row: &[f64]) -> Result<Self::Output> {
        if row.len() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "GradientBoostingClassifier expected {} features, got {}",
                self.n_features,
                row.len()
            )));
        }
        let probs = self.proba_row(row);
        let best_k = (0..self.classes.len())
            .max_by(|&a, &b| probs[a].total_cmp(&probs[b]))
            .unwrap_or(0);
        Ok(self.classes[best_k])
    }
}

fn update_binary_newton_leaves(
    tree: &mut FittedDecisionTreeRegressor,
    x: &Array2<f64>,
    y_enc: &[usize],
    raw: &[f64],
    indices: &[usize],
) {
    let n_nodes = tree.nodes.len();
    let mut num = vec![0.0; n_nodes];
    let mut den = vec![0.0; n_nodes];
    let mut row_buf = vec![0.0; x.ncols()];

    for &i in indices {
        for c in 0..x.ncols() {
            row_buf[c] = x[(i, c)];
        }
        let leaf = tree.leaf_index(&row_buf);
        let p = sigmoid(raw[i]);
        num[leaf] += (y_enc[i] as f64) - p;
        den[leaf] += (p * (1.0 - p)).max(1e-6);
    }

    for (idx, node) in tree.nodes.iter_mut().enumerate() {
        if let RegNode::Leaf { value } = node
            && den[idx] > 0.0
        {
            *value = (num[idx] / den[idx]).clamp(-10.0, 10.0);
        }
    }
}

fn update_multiclass_newton_leaves(
    tree: &mut FittedDecisionTreeRegressor,
    x: &Array2<f64>,
    y_enc: &[usize],
    probs: &[Vec<f64>],
    cls_idx: usize,
    k: usize,
    indices: &[usize],
) {
    let n_nodes = tree.nodes.len();
    let mut num = vec![0.0; n_nodes];
    let mut den = vec![0.0; n_nodes];
    let mut row_buf = vec![0.0; x.ncols()];
    let factor = (k - 1) as f64 / k as f64;

    for &i in indices {
        for c in 0..x.ncols() {
            row_buf[c] = x[(i, c)];
        }
        let leaf = tree.leaf_index(&row_buf);
        let p = probs[i][cls_idx];
        let target = if y_enc[i] == cls_idx { 1.0 } else { 0.0 };
        num[leaf] += target - p;
        den[leaf] += (p * (1.0 - p)).max(1e-6);
    }

    for (idx, node) in tree.nodes.iter_mut().enumerate() {
        if let RegNode::Leaf { value } = node
            && den[idx] > 0.0
        {
            *value = (factor * num[idx] / den[idx]).clamp(-10.0, 10.0);
        }
    }
}

pub(crate) fn softmax(raw: &[f64]) -> Vec<f64> {
    let max_v = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = raw.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

fn validate_gbm_params(
    n_estimators: usize,
    learning_rate: f64,
    subsample: f64,
    n_samples: usize,
    n_features: usize,
    y_len: usize,
) -> Result<()> {
    if n_estimators == 0 {
        return Err(MlError::invalid_param("n_estimators", "must be >= 1"));
    }
    if !(learning_rate > 0.0 && learning_rate.is_finite()) {
        return Err(MlError::invalid_param(
            "learning_rate",
            "must be finite and > 0.0",
        ));
    }
    if !(subsample > 0.0 && subsample <= 1.0) {
        return Err(MlError::invalid_param("subsample", "must be in (0.0, 1.0]"));
    }
    if n_samples == 0 || n_features == 0 {
        return Err(MlError::EmptyInput(
            "GradientBoosting requires non-empty input matrix".to_owned(),
        ));
    }
    if y_len != n_samples {
        return Err(MlError::ShapeMismatch(format!(
            "X has {n_samples} rows but y has {y_len}"
        )));
    }
    Ok(())
}

pub(crate) fn split_train_val(
    n_samples: usize,
    val_frac: f64,
    rng: &mut ChaCha8Rng,
) -> (Vec<usize>, Vec<usize>) {
    let mut idxs: Vec<usize> = (0..n_samples).collect();
    for i in (1..n_samples).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        idxs.swap(i, j);
    }
    let n_val = ((n_samples as f64) * val_frac.clamp(0.05, 0.4)).round() as usize;
    let n_val = n_val.clamp(1, n_samples - 1);
    let val = idxs.split_off(n_samples - n_val);
    (idxs, val)
}

fn subsample_without_replacement(pool: &[usize], frac: f64, rng: &mut ChaCha8Rng) -> Vec<usize> {
    let k = ((pool.len() as f64) * frac).round().max(1.0) as usize;
    let k = k.min(pool.len());
    let mut copy = pool.to_vec();
    for i in 0..k {
        let j = i + (rng.next_u64() as usize) % (copy.len() - i);
        copy.swap(i, j);
    }
    copy.truncate(k);
    copy
}

fn average_importances(trees: &[FittedDecisionTreeRegressor], n_features: usize) -> Vec<f64> {
    let refs: Vec<&FittedDecisionTreeRegressor> = trees.iter().collect();
    average_importances_refs(&refs, n_features)
}

fn average_importances_refs(trees: &[&FittedDecisionTreeRegressor], n_features: usize) -> Vec<f64> {
    let mut imp = vec![0.0; n_features];
    if trees.is_empty() {
        return imp;
    }
    for tree in trees {
        for (c, &v) in tree.feature_importances().iter().enumerate() {
            imp[c] += v;
        }
    }
    let sum: f64 = imp.iter().sum();
    if sum > 1e-15 {
        for v in &mut imp {
            *v /= sum;
        }
    }
    imp
}

impl FeatureImportances for FittedGradientBoostingRegressor {
    fn importance_scores(&self) -> Vec<f64> {
        self.feature_importances().to_vec()
    }
}

impl FeatureImportances for FittedGradientBoostingClassifier {
    fn importance_scores(&self) -> Vec<f64> {
        self.feature_importances().to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gbm_regressor_learns_nonlinear_quadratic() {
        let n = 80;
        let mut x = Array2::<f64>::zeros((n, 2));
        let mut y = Array1::<f64>::zeros(n);
        for i in 0..n {
            let v = -4.0 + 8.0 * (i as f64 / (n - 1) as f64);
            x[(i, 0)] = v;
            x[(i, 1)] = (i % 5) as f64 * 0.1;
            y[i] = v * v + 0.5 * v;
        }
        let fitted = GradientBoostingRegressor::new()
            .n_estimators(60)
            .learning_rate(0.1)
            .max_depth(3)
            .fit(&x, &y)
            .unwrap();
        let preds = fitted.predict(&x).unwrap();
        let mse: f64 = y
            .iter()
            .zip(preds.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / n as f64;
        assert!(mse < 0.25, "expected low MSE on quadratic, got {mse}");
        assert!(fitted.feature_importances()[0] > 0.8);
    }

    #[test]
    fn gbm_classifier_binary_and_multiclass() {
        let mut x = Array2::<f64>::zeros((60, 2));
        let mut y = Array1::<usize>::zeros(60);
        for i in 0..60 {
            let cls = i % 3;
            let cx = match cls {
                0 => -3.0,
                1 => 0.0,
                _ => 3.0,
            };
            let cy = if cls == 1 { 3.0 } else { -1.0 };
            x[(i, 0)] = cx + (i % 7) as f64 * 0.08;
            x[(i, 1)] = cy + (i % 5) as f64 * 0.08;
            y[i] = cls;
        }
        let fitted = GradientBoostingClassifier::new()
            .n_estimators(40)
            .learning_rate(0.15)
            .max_depth(3)
            .fit(&x, &y)
            .unwrap();
        let preds = fitted.predict(&x).unwrap();
        let acc = preds.iter().zip(y.iter()).filter(|(a, b)| a == b).count() as f64 / 60.0;
        assert!(acc > 0.95, "expected >95% multiclass accuracy, got {acc}");
    }
}
