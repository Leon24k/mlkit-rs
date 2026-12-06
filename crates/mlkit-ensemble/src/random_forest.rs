//! Parallel pure-Rust [`RandomForestRegressor`] and [`RandomForestClassifier`].

use std::collections::BTreeSet;

use mlkit_core::{FeatureImportances, Fit, MlError, Predict, PredictOne, PredictProba, Result};
use ndarray::{Array1, Array2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::tree::{
    ClassificationCriterion, DecisionTreeClassifier, DecisionTreeRegressor,
    FittedDecisionTreeClassifier, FittedDecisionTreeRegressor, MaxFeatures,
};

/// Parallel bootstrap-aggregated ensemble of [`DecisionTreeRegressor`]s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomForestRegressor {
    n_estimators: usize,
    max_depth: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
    max_features: MaxFeatures,
    bootstrap: bool,
    seed: u64,
}

impl Default for RandomForestRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl RandomForestRegressor {
    /// Create a [`RandomForestRegressor`] with `100` trees and bootstrap sampling.
    pub fn new() -> Self {
        Self {
            n_estimators: 100,
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: MaxFeatures::All,
            bootstrap: true,
            seed: 42,
        }
    }

    /// Number of trees in the forest.
    pub fn n_estimators(mut self, n: usize) -> Self {
        self.n_estimators = n;
        self
    }

    /// Maximum depth per tree.
    pub fn max_depth(mut self, depth: usize) -> Self {
        self.max_depth = Some(depth);
        self
    }

    /// Minimum samples required to split a node.
    pub fn min_samples_split(mut self, n: usize) -> Self {
        self.min_samples_split = n;
        self
    }

    /// Minimum samples required in a leaf.
    pub fn min_samples_leaf(mut self, n: usize) -> Self {
        self.min_samples_leaf = n;
        self
    }

    /// Candidate feature subsampling policy per split.
    pub fn max_features(mut self, max_features: MaxFeatures) -> Self {
        self.max_features = max_features;
        self
    }

    /// Enable or disable bootstrap resampling per tree.
    pub fn bootstrap(mut self, bootstrap: bool) -> Self {
        self.bootstrap = bootstrap;
        self
    }

    /// Deterministic base RNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Fitted state of [`RandomForestRegressor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedRandomForestRegressor {
    n_features: usize,
    trees: Vec<FittedDecisionTreeRegressor>,
    feature_importances: Vec<f64>,
}

impl FittedRandomForestRegressor {
    /// Averaged normalized feature importances across all trees.
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Number of fitted trees in the ensemble.
    pub fn n_estimators(&self) -> usize {
        self.trees.len()
    }
}

impl Fit<Array2<f64>, Array1<f64>> for RandomForestRegressor {
    type Fitted = FittedRandomForestRegressor;

    fn fit(&self, x: &Array2<f64>, y: &Array1<f64>) -> Result<Self::Fitted> {
        if self.n_estimators == 0 {
            return Err(MlError::invalid_param(
                "n_estimators",
                "RandomForestRegressor requires n_estimators >= 1",
            ));
        }
        let (n_samples, n_features) = x.dim();
        if n_samples == 0 || n_features == 0 {
            return Err(MlError::EmptyInput(
                "RandomForestRegressor requires non-empty input".to_owned(),
            ));
        }
        if y.len() != n_samples {
            return Err(MlError::ShapeMismatch(format!(
                "X has {n_samples} rows but y has {}",
                y.len()
            )));
        }

        let y_vec: Vec<f64> = y.iter().copied().collect();
        let base_tree = DecisionTreeRegressor {
            max_depth: self.max_depth,
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
            max_features: self.max_features,
            seed: self.seed,
        };

        let trees: Result<Vec<FittedDecisionTreeRegressor>> = (0..self.n_estimators)
            .into_par_iter()
            .map(|t| {
                let tree_seed = self
                    .seed
                    .wrapping_add((t as u64 + 1).wrapping_mul(0x9E37_79B9));
                let indices = if self.bootstrap {
                    bootstrap_indices(n_samples, tree_seed)
                } else {
                    (0..n_samples).collect()
                };
                base_tree.fit_indexed(x, &y_vec, &indices, tree_seed ^ 0x517C_C1B7)
            })
            .collect();
        let trees = trees?;

        let mut importances = vec![0.0; n_features];
        for tree in &trees {
            for (c, &imp) in tree.feature_importances().iter().enumerate() {
                importances[c] += imp;
            }
        }
        let inv = 1.0 / trees.len() as f64;
        for imp in &mut importances {
            *imp *= inv;
        }

        Ok(FittedRandomForestRegressor {
            n_features,
            trees,
            feature_importances: importances,
        })
    }
}

impl Predict<Array2<f64>> for FittedRandomForestRegressor {
    type Output = Array1<f64>;

    fn predict(&self, x: &Array2<f64>) -> Result<Self::Output> {
        if x.ncols() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "RandomForestRegressor expected {} features, got {}",
                self.n_features,
                x.ncols()
            )));
        }
        let inv = 1.0 / self.trees.len() as f64;
        let preds: Vec<f64> = (0..x.nrows())
            .into_par_iter()
            .map(|r| {
                let row: Vec<f64> = (0..self.n_features).map(|c| x[(r, c)]).collect();
                let sum: f64 = self.trees.iter().map(|t| t.predict_unchecked(&row)).sum();
                sum * inv
            })
            .collect();
        Ok(Array1::from_vec(preds))
    }
}

impl PredictOne<[f64]> for FittedRandomForestRegressor {
    type Output = f64;

    fn predict_one(&self, row: &[f64]) -> Result<Self::Output> {
        if row.len() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "RandomForestRegressor expected {} features, got {}",
                self.n_features,
                row.len()
            )));
        }
        let sum: f64 = self.trees.iter().map(|t| t.predict_unchecked(row)).sum();
        Ok(sum / self.trees.len() as f64)
    }
}

/// Parallel bootstrap-aggregated ensemble of [`DecisionTreeClassifier`]s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomForestClassifier {
    n_estimators: usize,
    max_depth: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
    max_features: MaxFeatures,
    criterion: ClassificationCriterion,
    bootstrap: bool,
    seed: u64,
}

impl Default for RandomForestClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl RandomForestClassifier {
    /// Create a [`RandomForestClassifier`] with `100` trees and `MaxFeatures::Sqrt`.
    pub fn new() -> Self {
        Self {
            n_estimators: 100,
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: MaxFeatures::Sqrt,
            criterion: ClassificationCriterion::Gini,
            bootstrap: true,
            seed: 42,
        }
    }

    /// Number of trees in the forest.
    pub fn n_estimators(mut self, n: usize) -> Self {
        self.n_estimators = n;
        self
    }

    /// Maximum depth per tree.
    pub fn max_depth(mut self, depth: usize) -> Self {
        self.max_depth = Some(depth);
        self
    }

    /// Minimum samples required to split a node.
    pub fn min_samples_split(mut self, n: usize) -> Self {
        self.min_samples_split = n;
        self
    }

    /// Minimum samples required in a leaf.
    pub fn min_samples_leaf(mut self, n: usize) -> Self {
        self.min_samples_leaf = n;
        self
    }

    /// Candidate feature subsampling policy per split.
    pub fn max_features(mut self, max_features: MaxFeatures) -> Self {
        self.max_features = max_features;
        self
    }

    /// Impurity criterion (`Gini` or `Entropy`).
    pub fn criterion(mut self, criterion: ClassificationCriterion) -> Self {
        self.criterion = criterion;
        self
    }

    /// Enable or disable bootstrap resampling per tree.
    pub fn bootstrap(mut self, bootstrap: bool) -> Self {
        self.bootstrap = bootstrap;
        self
    }

    /// Deterministic base RNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Fitted state of [`RandomForestClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedRandomForestClassifier {
    n_features: usize,
    classes: Vec<usize>,
    trees: Vec<FittedDecisionTreeClassifier>,
    feature_importances: Vec<f64>,
}

impl FittedRandomForestClassifier {
    /// Sorted unique classes observed during training.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// Averaged normalized feature importances across all trees.
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    fn proba_row(&self, row: &[f64]) -> Vec<f64> {
        let mut avg = vec![0.0; self.classes.len()];
        for tree in &self.trees {
            let p = tree.predict_proba_unchecked(row);
            for (k, &v) in p.iter().enumerate() {
                avg[k] += v;
            }
        }
        let inv = 1.0 / self.trees.len() as f64;
        for v in &mut avg {
            *v *= inv;
        }
        avg
    }
}

impl Fit<Array2<f64>, Array1<usize>> for RandomForestClassifier {
    type Fitted = FittedRandomForestClassifier;

    fn fit(&self, x: &Array2<f64>, y: &Array1<usize>) -> Result<Self::Fitted> {
        if self.n_estimators == 0 {
            return Err(MlError::invalid_param(
                "n_estimators",
                "RandomForestClassifier requires n_estimators >= 1",
            ));
        }
        let (n_samples, n_features) = x.dim();
        if n_samples == 0 || n_features == 0 {
            return Err(MlError::EmptyInput(
                "RandomForestClassifier requires non-empty input".to_owned(),
            ));
        }
        if y.len() != n_samples {
            return Err(MlError::ShapeMismatch(format!(
                "X has {n_samples} rows but y has {}",
                y.len()
            )));
        }

        let classes: Vec<usize> = y
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let y_encoded: Vec<usize> = y
            .iter()
            .map(|c| classes.binary_search(c).expect("class present"))
            .collect();

        let base_tree = DecisionTreeClassifier {
            max_depth: self.max_depth,
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
            max_features: self.max_features,
            criterion: self.criterion,
            seed: self.seed,
        };

        let trees: Result<Vec<FittedDecisionTreeClassifier>> = (0..self.n_estimators)
            .into_par_iter()
            .map(|t| {
                let tree_seed = self
                    .seed
                    .wrapping_add((t as u64 + 1).wrapping_mul(0x9E37_79B9));
                let indices = if self.bootstrap {
                    bootstrap_indices(n_samples, tree_seed)
                } else {
                    (0..n_samples).collect()
                };
                base_tree.fit_indexed(
                    x,
                    &y_encoded,
                    classes.clone(),
                    &indices,
                    tree_seed ^ 0x517C_C1B7,
                )
            })
            .collect();
        let trees = trees?;

        let mut importances = vec![0.0; n_features];
        for tree in &trees {
            for (c, &imp) in tree.feature_importances().iter().enumerate() {
                importances[c] += imp;
            }
        }
        let inv = 1.0 / trees.len() as f64;
        for imp in &mut importances {
            *imp *= inv;
        }

        Ok(FittedRandomForestClassifier {
            n_features,
            classes,
            trees,
            feature_importances: importances,
        })
    }
}

impl PredictProba<Array2<f64>> for FittedRandomForestClassifier {
    fn predict_proba(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        if x.ncols() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "RandomForestClassifier expected {} features, got {}",
                self.n_features,
                x.ncols()
            )));
        }
        let n_classes = self.classes.len();
        let rows: Vec<Vec<f64>> = (0..x.nrows())
            .into_par_iter()
            .map(|r| {
                let row: Vec<f64> = (0..self.n_features).map(|c| x[(r, c)]).collect();
                self.proba_row(&row)
            })
            .collect();
        let mut out = Array2::<f64>::zeros((x.nrows(), n_classes));
        for (r, probs) in rows.into_iter().enumerate() {
            for (k, p) in probs.into_iter().enumerate() {
                out[(r, k)] = p;
            }
        }
        Ok(out)
    }
}

impl Predict<Array2<f64>> for FittedRandomForestClassifier {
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

impl PredictOne<[f64]> for FittedRandomForestClassifier {
    type Output = usize;

    fn predict_one(&self, row: &[f64]) -> Result<Self::Output> {
        if row.len() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "RandomForestClassifier expected {} features, got {}",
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

fn bootstrap_indices(n_samples: usize, seed: u64) -> Vec<usize> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n_samples)
        .map(|_| (rng.next_u64() as usize) % n_samples)
        .collect()
}

impl FeatureImportances for FittedRandomForestRegressor {
    fn importance_scores(&self) -> Vec<f64> {
        self.feature_importances().to_vec()
    }
}

impl FeatureImportances for FittedRandomForestClassifier {
    fn importance_scores(&self) -> Vec<f64> {
        self.feature_importances().to_vec()
    }
}
