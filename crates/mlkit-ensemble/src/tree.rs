//! Pure-Rust CART [`DecisionTreeRegressor`] and [`DecisionTreeClassifier`].

use std::collections::BTreeSet;

use mlkit_core::{FeatureImportances, Fit, MlError, Predict, PredictOne, PredictProba, Result};
use ndarray::{Array1, Array2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Impurity criterion for [`DecisionTreeClassifier`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ClassificationCriterion {
    /// Gini impurity.
    #[default]
    Gini,
    /// Shannon information gain (entropy).
    Entropy,
}

/// Feature subsampling policy per split node (used in both standalone trees and Random Forest).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaxFeatures {
    /// Evaluate all features at every split.
    #[default]
    All,
    /// Evaluate `floor(sqrt(n_features)).max(1)` randomly sampled features per split.
    Sqrt,
    /// Evaluate `floor(log2(n_features)).max(1)` randomly sampled features per split.
    Log2,
    /// Evaluate an exact number of randomly sampled features per split.
    Count(usize),
}

impl MaxFeatures {
    pub(crate) fn resolve(self, n_features: usize) -> usize {
        match self {
            Self::All => n_features,
            Self::Sqrt => (n_features as f64).sqrt().floor().max(1.0) as usize,
            Self::Log2 => (n_features as f64).log2().floor().max(1.0) as usize,
            Self::Count(k) => k.clamp(1, n_features),
        }
    }
}

/// Internal flat-arena node representation for cache-friendly inference and clean `serde`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum RegNode {
    Leaf {
        value: f64,
    },
    Split {
        feature: usize,
        threshold: f64,
        left: usize,
        right: usize,
    },
}

/// CART regression tree minimizing mean squared error (variance reduction).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionTreeRegressor {
    pub(crate) max_depth: Option<usize>,
    pub(crate) min_samples_split: usize,
    pub(crate) min_samples_leaf: usize,
    pub(crate) max_features: MaxFeatures,
    pub(crate) seed: u64,
}

impl Default for DecisionTreeRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl DecisionTreeRegressor {
    /// Create a [`DecisionTreeRegressor`] with sensible defaults.
    pub fn new() -> Self {
        Self {
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: MaxFeatures::All,
            seed: 42,
        }
    }

    /// Maximum depth of the tree (`None` means unlimited).
    pub fn max_depth(mut self, depth: usize) -> Self {
        self.max_depth = Some(depth);
        self
    }

    /// Minimum samples required to split an internal node.
    pub fn min_samples_split(mut self, n: usize) -> Self {
        self.min_samples_split = n;
        self
    }

    /// Minimum samples required in each leaf node.
    pub fn min_samples_leaf(mut self, n: usize) -> Self {
        self.min_samples_leaf = n;
        self
    }

    /// Number of candidate features considered at each split.
    pub fn max_features(mut self, max_features: MaxFeatures) -> Self {
        self.max_features = max_features;
        self
    }

    /// Deterministic RNG seed for feature subsampling.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Internal helper used by Random Forest & Gradient Boosting to fit on an index subset
    /// with optional sample weights and return the fitted tree plus raw weighted impurity gains.
    pub(crate) fn fit_indexed(
        &self,
        x: &Array2<f64>,
        y: &[f64],
        sample_indices: &[usize],
        seed: u64,
    ) -> Result<FittedDecisionTreeRegressor> {
        let n_features = x.ncols();
        if sample_indices.is_empty() || n_features == 0 {
            return Err(MlError::EmptyInput(
                "DecisionTreeRegressor requires non-empty input".to_owned(),
            ));
        }
        if self.min_samples_split < 2 {
            return Err(MlError::invalid_param("min_samples_split", "must be >= 2"));
        }
        if self.min_samples_leaf < 1 {
            return Err(MlError::invalid_param("min_samples_leaf", "must be >= 1"));
        }

        let mut nodes = Vec::new();
        let mut importances = vec![0.0; n_features];
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let k_features = self.max_features.resolve(n_features);

        let mut work = sample_indices.to_vec();
        build_reg_node(
            x,
            y,
            &mut work,
            0,
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
            k_features,
            &mut rng,
            &mut nodes,
            &mut importances,
        );

        let total_imp: f64 = importances.iter().sum();
        if total_imp > 1e-15 {
            for imp in &mut importances {
                *imp /= total_imp;
            }
        }

        Ok(FittedDecisionTreeRegressor {
            n_features,
            nodes,
            feature_importances: importances,
        })
    }
}

/// Fitted state of [`DecisionTreeRegressor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedDecisionTreeRegressor {
    pub(crate) n_features: usize,
    pub(crate) nodes: Vec<RegNode>,
    pub(crate) feature_importances: Vec<f64>,
}

impl FittedDecisionTreeRegressor {
    /// Normalized impurity-based feature importances summing to `1.0`.
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Number of nodes (internal + leaves) in the fitted tree.
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Traverse the tree and return the leaf node index for `row`.
    #[inline]
    pub(crate) fn leaf_index(&self, row: &[f64]) -> usize {
        let mut idx = 0;
        loop {
            match self.nodes[idx] {
                RegNode::Leaf { .. } => return idx,
                RegNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    idx = if row[feature] <= threshold {
                        left
                    } else {
                        right
                    };
                }
            }
        }
    }

    /// Predict value for a single feature slice without bounds-check overhead.
    #[inline]
    pub(crate) fn predict_unchecked(&self, row: &[f64]) -> f64 {
        let mut idx = 0;
        loop {
            match self.nodes[idx] {
                RegNode::Leaf { value } => return value,
                RegNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    idx = if row[feature] <= threshold {
                        left
                    } else {
                        right
                    };
                }
            }
        }
    }
}

impl Fit<Array2<f64>, Array1<f64>> for DecisionTreeRegressor {
    type Fitted = FittedDecisionTreeRegressor;

    fn fit(&self, x: &Array2<f64>, y: &Array1<f64>) -> Result<Self::Fitted> {
        let n = x.nrows();
        if n == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput(
                "DecisionTreeRegressor requires non-empty input".to_owned(),
            ));
        }
        if y.len() != n {
            return Err(MlError::ShapeMismatch(format!(
                "X has {n} rows but y has {}",
                y.len()
            )));
        }
        let y_slice: Vec<f64> = y.iter().copied().collect();
        let all: Vec<usize> = (0..n).collect();
        self.fit_indexed(x, &y_slice, &all, self.seed)
    }
}

impl Predict<Array2<f64>> for FittedDecisionTreeRegressor {
    type Output = Array1<f64>;

    fn predict(&self, x: &Array2<f64>) -> Result<Self::Output> {
        if x.ncols() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "DecisionTreeRegressor expected {} features, got {}",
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

impl PredictOne<[f64]> for FittedDecisionTreeRegressor {
    type Output = f64;

    fn predict_one(&self, row: &[f64]) -> Result<Self::Output> {
        if row.len() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "DecisionTreeRegressor expected {} features, got {}",
                self.n_features,
                row.len()
            )));
        }
        Ok(self.predict_unchecked(row))
    }
}

#[allow(clippy::too_many_arguments)]
fn build_reg_node(
    x: &Array2<f64>,
    y: &[f64],
    indices: &mut [usize],
    depth: usize,
    max_depth: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
    k_features: usize,
    rng: &mut ChaCha8Rng,
    nodes: &mut Vec<RegNode>,
    importances: &mut [f64],
) -> usize {
    let n = indices.len();
    let sum_y: f64 = indices.iter().map(|&i| y[i]).sum();
    let mean_y = sum_y / n as f64;
    let total_sse: f64 = indices.iter().map(|&i| (y[i] - mean_y).powi(2)).sum();

    let node_idx = nodes.len();
    nodes.push(RegNode::Leaf { value: mean_y });

    let reached_max_depth = max_depth.is_some_and(|d| depth >= d);
    if reached_max_depth || n < min_samples_split || n < 2 * min_samples_leaf || total_sse <= 1e-12
    {
        return node_idx;
    }

    let n_features = x.ncols();
    let features = sample_features(n_features, k_features, rng);

    let mut best_gain = 0.0_f64;
    let mut best_feature = 0usize;
    let mut best_threshold = 0.0_f64;
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(n);

    for feat in features {
        pairs.clear();
        for &idx in indices.iter() {
            pairs.push((x[(idx, feat)], y[idx]));
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut left_sum = 0.0;
        let mut left_sq = 0.0;
        let total_sq: f64 = pairs.iter().map(|&(_, yi)| yi * yi).sum();

        for split_pos in 0..(n - 1) {
            let (xv, yv) = pairs[split_pos];
            left_sum += yv;
            left_sq += yv * yv;
            let left_n = split_pos + 1;
            let right_n = n - left_n;

            if left_n < min_samples_leaf || right_n < min_samples_leaf {
                continue;
            }
            let next_x = pairs[split_pos + 1].0;
            if (next_x - xv).abs() <= 1e-12 {
                continue;
            }

            let right_sum = sum_y - left_sum;
            let right_sq = total_sq - left_sq;
            let left_sse = (left_sq - (left_sum * left_sum) / left_n as f64).max(0.0);
            let right_sse = (right_sq - (right_sum * right_sum) / right_n as f64).max(0.0);
            let gain = total_sse - (left_sse + right_sse);

            if gain > best_gain + 1e-12 {
                best_gain = gain;
                best_feature = feat;
                best_threshold = f64::midpoint(xv, next_x);
            }
        }
    }

    if best_gain <= 1e-12 {
        return node_idx;
    }

    // Partition indices in place
    let split_mid = partition_indices(indices, |idx| x[(idx, best_feature)] <= best_threshold);
    if split_mid < min_samples_leaf || (n - split_mid) < min_samples_leaf {
        return node_idx;
    }

    importances[best_feature] += best_gain;
    let (left_slice, right_slice) = indices.split_at_mut(split_mid);

    let left_child = build_reg_node(
        x,
        y,
        left_slice,
        depth + 1,
        max_depth,
        min_samples_split,
        min_samples_leaf,
        k_features,
        rng,
        nodes,
        importances,
    );
    let right_child = build_reg_node(
        x,
        y,
        right_slice,
        depth + 1,
        max_depth,
        min_samples_split,
        min_samples_leaf,
        k_features,
        rng,
        nodes,
        importances,
    );

    nodes[node_idx] = RegNode::Split {
        feature: best_feature,
        threshold: best_threshold,
        left: left_child,
        right: right_child,
    };
    node_idx
}

// ---------------------------------------------------------------------------
// Classification Tree
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum ClsNode {
    Leaf {
        probs: Vec<f64>,
        class_idx: usize,
    },
    Split {
        feature: usize,
        threshold: f64,
        left: usize,
        right: usize,
    },
}

/// CART classification tree minimizing Gini impurity or Shannon entropy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionTreeClassifier {
    pub(crate) max_depth: Option<usize>,
    pub(crate) min_samples_split: usize,
    pub(crate) min_samples_leaf: usize,
    pub(crate) max_features: MaxFeatures,
    pub(crate) criterion: ClassificationCriterion,
    pub(crate) seed: u64,
}

impl Default for DecisionTreeClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl DecisionTreeClassifier {
    /// Create a [`DecisionTreeClassifier`] with Gini impurity.
    pub fn new() -> Self {
        Self {
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: MaxFeatures::All,
            criterion: ClassificationCriterion::Gini,
            seed: 42,
        }
    }

    /// Maximum depth of the tree.
    pub fn max_depth(mut self, depth: usize) -> Self {
        self.max_depth = Some(depth);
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

    /// Number of candidate features considered per split.
    pub fn max_features(mut self, max_features: MaxFeatures) -> Self {
        self.max_features = max_features;
        self
    }

    /// Impurity criterion (`Gini` or `Entropy`).
    pub fn criterion(mut self, criterion: ClassificationCriterion) -> Self {
        self.criterion = criterion;
        self
    }

    /// Deterministic RNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub(crate) fn fit_indexed(
        &self,
        x: &Array2<f64>,
        y_encoded: &[usize],
        classes: Vec<usize>,
        sample_indices: &[usize],
        seed: u64,
    ) -> Result<FittedDecisionTreeClassifier> {
        let n_features = x.ncols();
        if sample_indices.is_empty() || n_features == 0 {
            return Err(MlError::EmptyInput(
                "DecisionTreeClassifier requires non-empty input".to_owned(),
            ));
        }
        if self.min_samples_split < 2 {
            return Err(MlError::invalid_param("min_samples_split", "must be >= 2"));
        }
        if self.min_samples_leaf < 1 {
            return Err(MlError::invalid_param("min_samples_leaf", "must be >= 1"));
        }

        let n_classes = classes.len();
        let mut nodes = Vec::new();
        let mut importances = vec![0.0; n_features];
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let k_features = self.max_features.resolve(n_features);
        let mut work = sample_indices.to_vec();

        build_cls_node(
            x,
            y_encoded,
            n_classes,
            &mut work,
            0,
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
            k_features,
            self.criterion,
            &mut rng,
            &mut nodes,
            &mut importances,
        );

        let total_imp: f64 = importances.iter().sum();
        if total_imp > 1e-15 {
            for imp in &mut importances {
                *imp /= total_imp;
            }
        }

        Ok(FittedDecisionTreeClassifier {
            n_features,
            classes,
            nodes,
            feature_importances: importances,
        })
    }
}

/// Fitted state of [`DecisionTreeClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedDecisionTreeClassifier {
    pub(crate) n_features: usize,
    pub(crate) classes: Vec<usize>,
    pub(crate) nodes: Vec<ClsNode>,
    pub(crate) feature_importances: Vec<f64>,
}

impl FittedDecisionTreeClassifier {
    /// Sorted unique classes observed during training.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// Normalized impurity-based feature importances summing to `1.0`.
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    #[inline]
    pub(crate) fn predict_proba_unchecked(&self, row: &[f64]) -> &[f64] {
        let mut idx = 0;
        loop {
            match &self.nodes[idx] {
                ClsNode::Leaf { probs, .. } => return probs,
                ClsNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    idx = if row[*feature] <= *threshold {
                        *left
                    } else {
                        *right
                    };
                }
            }
        }
    }

    #[inline]
    pub(crate) fn predict_unchecked(&self, row: &[f64]) -> usize {
        let mut idx = 0;
        loop {
            match &self.nodes[idx] {
                ClsNode::Leaf { class_idx, .. } => return self.classes[*class_idx],
                ClsNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    idx = if row[*feature] <= *threshold {
                        *left
                    } else {
                        *right
                    };
                }
            }
        }
    }
}

impl Fit<Array2<f64>, Array1<usize>> for DecisionTreeClassifier {
    type Fitted = FittedDecisionTreeClassifier;

    fn fit(&self, x: &Array2<f64>, y: &Array1<usize>) -> Result<Self::Fitted> {
        let n = x.nrows();
        if n == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput(
                "DecisionTreeClassifier requires non-empty input".to_owned(),
            ));
        }
        if y.len() != n {
            return Err(MlError::ShapeMismatch(format!(
                "X has {n} rows but y has {}",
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
        let all: Vec<usize> = (0..n).collect();
        self.fit_indexed(x, &y_encoded, classes, &all, self.seed)
    }
}

impl PredictProba<Array2<f64>> for FittedDecisionTreeClassifier {
    fn predict_proba(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        if x.ncols() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "DecisionTreeClassifier expected {} features, got {}",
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
            let probs = self.predict_proba_unchecked(&buf);
            for (k, &p) in probs.iter().enumerate() {
                out[(r, k)] = p;
            }
        }
        Ok(out)
    }
}

impl Predict<Array2<f64>> for FittedDecisionTreeClassifier {
    type Output = Array1<usize>;

    fn predict(&self, x: &Array2<f64>) -> Result<Self::Output> {
        if x.ncols() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "DecisionTreeClassifier expected {} features, got {}",
                self.n_features,
                x.ncols()
            )));
        }
        let mut out = Array1::<usize>::zeros(x.nrows());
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

impl PredictOne<[f64]> for FittedDecisionTreeClassifier {
    type Output = usize;

    fn predict_one(&self, row: &[f64]) -> Result<Self::Output> {
        if row.len() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "DecisionTreeClassifier expected {} features, got {}",
                self.n_features,
                row.len()
            )));
        }
        Ok(self.predict_unchecked(row))
    }
}

#[allow(clippy::too_many_arguments)]
fn build_cls_node(
    x: &Array2<f64>,
    y: &[usize],
    n_classes: usize,
    indices: &mut [usize],
    depth: usize,
    max_depth: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
    k_features: usize,
    criterion: ClassificationCriterion,
    rng: &mut ChaCha8Rng,
    nodes: &mut Vec<ClsNode>,
    importances: &mut [f64],
) -> usize {
    let n = indices.len();
    let mut total_counts = vec![0usize; n_classes];
    for &idx in indices.iter() {
        total_counts[y[idx]] += 1;
    }
    let probs: Vec<f64> = total_counts.iter().map(|&c| c as f64 / n as f64).collect();
    let class_idx = total_counts
        .iter()
        .enumerate()
        .max_by_key(|&(_, &c)| c)
        .map_or(0, |(i, _)| i);
    let parent_imp = impurity(&total_counts, n, criterion);

    let node_idx = nodes.len();
    nodes.push(ClsNode::Leaf { probs, class_idx });

    let reached_max_depth = max_depth.is_some_and(|d| depth >= d);
    if reached_max_depth || n < min_samples_split || n < 2 * min_samples_leaf || parent_imp <= 1e-12
    {
        return node_idx;
    }

    let n_features = x.ncols();
    let features = sample_features(n_features, k_features, rng);

    let mut found_split = false;
    let mut best_gain = -1e-12_f64;
    let mut best_feature = 0usize;
    let mut best_threshold = 0.0_f64;
    let mut pairs: Vec<(f64, usize)> = Vec::with_capacity(n);
    let mut left_counts = vec![0usize; n_classes];
    let mut right_counts = vec![0usize; n_classes];

    for feat in features {
        pairs.clear();
        for &idx in indices.iter() {
            pairs.push((x[(idx, feat)], y[idx]));
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

        left_counts.fill(0);
        right_counts.copy_from_slice(&total_counts);

        for split_pos in 0..(n - 1) {
            let (xv, cls) = pairs[split_pos];
            left_counts[cls] += 1;
            right_counts[cls] -= 1;

            let left_n = split_pos + 1;
            let right_n = n - left_n;
            if left_n < min_samples_leaf || right_n < min_samples_leaf {
                continue;
            }
            let next_x = pairs[split_pos + 1].0;
            if (next_x - xv).abs() <= 1e-12 {
                continue;
            }

            let left_imp = impurity(&left_counts, left_n, criterion);
            let right_imp = impurity(&right_counts, right_n, criterion);
            let weighted_imp = (left_n as f64 * left_imp + right_n as f64 * right_imp) / n as f64;
            let gain = (parent_imp - weighted_imp) * n as f64;

            if gain >= -1e-12 && (!found_split || gain > best_gain + 1e-12) {
                found_split = true;
                best_gain = gain.max(0.0);
                best_feature = feat;
                best_threshold = f64::midpoint(xv, next_x);
            }
        }
    }

    if !found_split {
        return node_idx;
    }

    let split_mid = partition_indices(indices, |idx| x[(idx, best_feature)] <= best_threshold);
    if split_mid < min_samples_leaf || (n - split_mid) < min_samples_leaf {
        return node_idx;
    }

    importances[best_feature] += best_gain;
    let (left_slice, right_slice) = indices.split_at_mut(split_mid);

    let left_child = build_cls_node(
        x,
        y,
        n_classes,
        left_slice,
        depth + 1,
        max_depth,
        min_samples_split,
        min_samples_leaf,
        k_features,
        criterion,
        rng,
        nodes,
        importances,
    );
    let right_child = build_cls_node(
        x,
        y,
        n_classes,
        right_slice,
        depth + 1,
        max_depth,
        min_samples_split,
        min_samples_leaf,
        k_features,
        criterion,
        rng,
        nodes,
        importances,
    );

    nodes[node_idx] = ClsNode::Split {
        feature: best_feature,
        threshold: best_threshold,
        left: left_child,
        right: right_child,
    };
    node_idx
}

#[inline]
fn impurity(counts: &[usize], total: usize, criterion: ClassificationCriterion) -> f64 {
    let denom = total as f64;
    match criterion {
        ClassificationCriterion::Gini => {
            let sum_sq: f64 = counts
                .iter()
                .map(|&c| {
                    let p = c as f64 / denom;
                    p * p
                })
                .sum();
            1.0 - sum_sq
        }
        ClassificationCriterion::Entropy => counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = c as f64 / denom;
                -p * p.ln()
            })
            .sum(),
    }
}

fn sample_features(n_features: usize, k: usize, rng: &mut ChaCha8Rng) -> Vec<usize> {
    let mut feats: Vec<usize> = (0..n_features).collect();
    if k >= n_features {
        return feats;
    }
    for i in 0..k {
        let j = i + (rng.next_u64() as usize) % (n_features - i);
        feats.swap(i, j);
    }
    feats.truncate(k);
    feats
}

fn partition_indices(indices: &mut [usize], pred: impl Fn(usize) -> bool) -> usize {
    let mut i = 0;
    for j in 0..indices.len() {
        if pred(indices[j]) {
            indices.swap(i, j);
            i += 1;
        }
    }
    i
}

impl FeatureImportances for FittedDecisionTreeRegressor {
    fn importance_scores(&self) -> Vec<f64> {
        self.feature_importances().to_vec()
    }
}

impl FeatureImportances for FittedDecisionTreeClassifier {
    fn importance_scores(&self) -> Vec<f64> {
        self.feature_importances().to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn decision_tree_classifier_learns_xor_with_depth_2() {
        let x = array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
        let y = array![0usize, 1, 1, 0];
        let fitted = DecisionTreeClassifier::new()
            .max_depth(2)
            .fit(&x, &y)
            .unwrap();
        assert_eq!(fitted.predict(&x).unwrap(), y);
    }

    #[test]
    fn decision_tree_regressor_fits_step_function() {
        let x = array![[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]];
        let y = array![1.0, 1.0, 1.0, 10.0, 10.0, 10.0];
        let fitted = DecisionTreeRegressor::new()
            .max_depth(2)
            .fit(&x, &y)
            .unwrap();
        let preds = fitted.predict(&x).unwrap();
        for (p, t) in preds.iter().zip(y.iter()) {
            assert!((p - t).abs() < 1e-12);
        }
    }
}
