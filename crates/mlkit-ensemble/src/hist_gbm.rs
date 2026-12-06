//! Histogram-based gradient boosting (`LightGBM` / scikit-learn `HistGradientBoosting*` style):
//! [`HistGradientBoostingRegressor`] and [`HistGradientBoostingClassifier`].
//!
//! - Features are quantile-binned once into `u8` codes (`max_bins <= 255`), so split
//!   finding costs `O(n_bins)` per feature instead of `O(n log n)`.
//! - Trees grow **leaf-wise** (best-first) up to `max_leaf_nodes`, with the histogram
//!   subtraction trick (only the smaller child histogram is built).
//! - **Native missing values**: `NaN` gets its own bin; each split learns whether
//!   missing values go left or right.
//! - Second-order (Newton) leaf values with **L1** (`l1_regularization`) and **L2**
//!   (`l2_regularization`) penalties, like `XGBoost` / `LightGBM`.
//! - Histogram building and split search run in parallel over features (`rayon`).

use std::collections::BTreeSet;
use std::ops::Index;

use mlkit_core::{FeatureImportances, Fit, MlError, Predict, PredictOne, PredictProba, Result};
use ndarray::{Array1, Array2, ArrayView1};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::gbm::{RegressionLoss, softmax, split_train_val};
use crate::linear::sigmoid;

/// Bin code reserved for missing (`NaN`) values.
const MISSING: u8 = 255;
/// Histogram slots per feature (254 value bins at most + 1 missing bin, padded to 256).
const SLOTS: usize = 256;
/// Below this many `(row, feature)` cells a node histogram is built on one thread.
const PAR_MIN_WORK: usize = 1 << 19;
/// Split search runs on one thread for fewer features than this.
const PAR_MIN_FEATURES: usize = 64;

// ---------------------------------------------------------------------------
// Hyperparameters shared by regressor and classifier
// ---------------------------------------------------------------------------

/// Tree-growing and boosting hyperparameters shared by both histogram GBMs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct HistParams {
    max_iter: usize,
    learning_rate: f64,
    max_leaf_nodes: usize,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    min_hessian_in_leaf: f64,
    l1_regularization: f64,
    l2_regularization: f64,
    max_bins: usize,
    early_stopping_rounds: Option<usize>,
    validation_fraction: f64,
    seed: u64,
}

impl Default for HistParams {
    fn default() -> Self {
        Self {
            max_iter: 100,
            learning_rate: 0.1,
            max_leaf_nodes: 31,
            max_depth: None,
            min_samples_leaf: 20,
            min_hessian_in_leaf: 1e-3,
            l1_regularization: 0.0,
            l2_regularization: 0.0,
            max_bins: 255,
            early_stopping_rounds: None,
            validation_fraction: 0.1,
            seed: 42,
        }
    }
}

impl HistParams {
    fn validate(&self, n_samples: usize, n_features: usize, y_len: usize) -> Result<()> {
        let bad = |name: &str, reason: &str| Err(MlError::invalid_param(name, reason));
        if self.max_iter == 0 {
            return bad("max_iter", "must be >= 1");
        }
        if !(self.learning_rate > 0.0 && self.learning_rate.is_finite()) {
            return bad("learning_rate", "must be finite and > 0.0");
        }
        if self.max_leaf_nodes < 2 {
            return bad("max_leaf_nodes", "must be >= 2");
        }
        if self.max_depth == Some(0) {
            return bad("max_depth", "must be >= 1");
        }
        if self.min_samples_leaf == 0 {
            return bad("min_samples_leaf", "must be >= 1");
        }
        if !(self.l1_regularization >= 0.0 && self.l2_regularization >= 0.0) {
            return bad("regularization", "l1/l2 penalties must be >= 0.0");
        }
        if !(2..=255).contains(&self.max_bins) {
            return bad("max_bins", "must be in [2, 255]");
        }
        if n_samples == 0 || n_features == 0 {
            return Err(MlError::EmptyInput(
                "HistGradientBoosting requires a non-empty input matrix".to_owned(),
            ));
        }
        if y_len != n_samples {
            return Err(MlError::ShapeMismatch(format!(
                "X has {n_samples} rows but y has {y_len}"
            )));
        }
        Ok(())
    }
}

macro_rules! hist_builder_methods {
    () => {
        /// Maximum number of boosting iterations (per class for multiclass).
        pub fn max_iter(mut self, n: usize) -> Self {
            self.params.max_iter = n;
            self
        }

        /// Shrinkage applied to every leaf value.
        pub fn learning_rate(mut self, lr: f64) -> Self {
            self.params.learning_rate = lr;
            self
        }

        /// Maximum leaves per tree (leaf-wise growth). Default `31`.
        pub fn max_leaf_nodes(mut self, n: usize) -> Self {
            self.params.max_leaf_nodes = n;
            self
        }

        /// Optional maximum tree depth. Default unlimited (bounded by `max_leaf_nodes`).
        pub fn max_depth(mut self, depth: Option<usize>) -> Self {
            self.params.max_depth = depth;
            self
        }

        /// Minimum samples per leaf. Default `20`.
        pub fn min_samples_leaf(mut self, n: usize) -> Self {
            self.params.min_samples_leaf = n;
            self
        }

        /// Minimum hessian sum per leaf. Default `1e-3`.
        pub fn min_hessian_in_leaf(mut self, h: f64) -> Self {
            self.params.min_hessian_in_leaf = h;
            self
        }

        /// L1 penalty on leaf values (soft-thresholds gradient sums). Default `0`.
        pub fn l1_regularization(mut self, alpha: f64) -> Self {
            self.params.l1_regularization = alpha;
            self
        }

        /// L2 penalty on leaf values (added to hessian sums). Default `0`.
        pub fn l2_regularization(mut self, lambda: f64) -> Self {
            self.params.l2_regularization = lambda;
            self
        }

        /// Maximum bins per feature in `[2, 255]`, excluding the missing-value bin. Default `255`.
        pub fn max_bins(mut self, n: usize) -> Self {
            self.params.max_bins = n;
            self
        }

        /// Stop when the held-out loss has not improved for `rounds` iterations.
        pub fn early_stopping(mut self, rounds: usize, validation_fraction: f64) -> Self {
            self.params.early_stopping_rounds = Some(rounds);
            self.params.validation_fraction = validation_fraction;
            self
        }

        /// Deterministic seed (validation split).
        pub fn seed(mut self, seed: u64) -> Self {
            self.params.seed = seed;
            self
        }
    };
}

// ---------------------------------------------------------------------------
// Binning
// ---------------------------------------------------------------------------

/// Per-feature quantile bin edges: value `v` maps to the first bin `b` with `v <= edges[b]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct BinMapper {
    edges: Vec<Vec<f64>>,
}

impl BinMapper {
    fn fit(x: &Array2<f64>, rows: &[usize], max_bins: usize) -> Self {
        let edges = (0..x.ncols())
            .into_par_iter()
            .map(|f| {
                let mut vals: Vec<f64> = rows
                    .iter()
                    .map(|&i| x[(i, f)])
                    .filter(|v| !v.is_nan())
                    .collect();
                vals.sort_by(f64::total_cmp);
                let mut distinct = vals.clone();
                distinct.dedup();
                if distinct.len() <= max_bins {
                    distinct
                        .windows(2)
                        .map(|w| f64::midpoint(w[0], w[1]))
                        .collect()
                } else {
                    let mut e: Vec<f64> = (1..max_bins)
                        .map(|k| vals[k * vals.len() / max_bins])
                        .collect();
                    e.dedup();
                    e
                }
            })
            .collect();
        Self { edges }
    }

    #[inline]
    fn bin(edges: &[f64], v: f64) -> u8 {
        if v.is_nan() {
            MISSING
        } else {
            edges.partition_point(|&e| e < v) as u8
        }
    }

    /// Column-major `u8` codes: `out[f * n + i]`.
    fn transform(&self, x: &Array2<f64>) -> Vec<u8> {
        let n = x.nrows();
        let mut out = vec![0u8; n * self.edges.len()];
        out.par_chunks_mut(n.max(1))
            .zip(&self.edges)
            .enumerate()
            .for_each(|(f, (col, edges))| {
                for (i, slot) in col.iter_mut().enumerate() {
                    *slot = Self::bin(edges, x[(i, f)]);
                }
            });
        out
    }
}

// ---------------------------------------------------------------------------
// Trees
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum HistNode {
    Split {
        feature: usize,
        threshold: f64,
        bin: u8,
        missing_left: bool,
        left: u32,
        right: u32,
    },
    Leaf {
        value: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct HistTree {
    nodes: Vec<HistNode>,
}

impl HistTree {
    #[inline]
    fn predict<R: Index<usize, Output = f64> + ?Sized>(&self, row: &R) -> f64 {
        let mut i = 0usize;
        loop {
            match &self.nodes[i] {
                HistNode::Leaf { value } => return *value,
                HistNode::Split {
                    feature,
                    threshold,
                    missing_left,
                    left,
                    right,
                    ..
                } => {
                    let v = row[*feature];
                    let go_left = if v.is_nan() {
                        *missing_left
                    } else {
                        v <= *threshold
                    };
                    i = if go_left { *left } else { *right } as usize;
                }
            }
        }
    }

    #[inline]
    fn predict_binned(&self, binned: &[u8], n: usize, row: usize) -> f64 {
        let mut i = 0usize;
        loop {
            match &self.nodes[i] {
                HistNode::Leaf { value } => return *value,
                HistNode::Split {
                    feature,
                    bin,
                    missing_left,
                    left,
                    right,
                    ..
                } => {
                    let b = binned[feature * n + row];
                    let go_left = if b == MISSING {
                        *missing_left
                    } else {
                        b <= *bin
                    };
                    i = if go_left { *left } else { *right } as usize;
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct HBin {
    g: f64,
    h: f64,
    n: u32,
}

#[derive(Debug, Clone, Copy)]
struct SplitInfo {
    gain: f64,
    feature: usize,
    bin: u8,
    missing_left: bool,
    gl: f64,
    hl: f64,
}

/// Everything constant while growing the trees of one model.
struct Grower<'a> {
    p: &'a HistParams,
    binned: &'a [u8],
    n: usize,
    edges: &'a [Vec<f64>],
}

impl Grower<'_> {
    /// Soft-threshold for L1 regularization.
    #[inline]
    fn threshold_g(&self, g: f64) -> f64 {
        let a = self.p.l1_regularization;
        g.signum() * (g.abs() - a).max(0.0)
    }

    #[inline]
    fn score(&self, g: f64, h: f64) -> f64 {
        let t = self.threshold_g(g);
        t * t / (h + self.p.l2_regularization)
    }

    #[inline]
    fn leaf_value(&self, g: f64, h: f64) -> f64 {
        -self.p.learning_rate * self.threshold_g(g) / (h + self.p.l2_regularization).max(1e-12)
    }

    fn build_hist(&self, idx: &[u32], grad: &[f64], hess: &[f64]) -> Vec<HBin> {
        // Gather gradients once in node order so the per-feature loops stream them.
        let ordered: Vec<(f64, f64)> = idx
            .iter()
            .map(|&i| (grad[i as usize], hess[i as usize]))
            .collect();
        let mut hist = vec![HBin::default(); self.edges.len() * SLOTS];
        let fill = |(f, h): (usize, &mut [HBin])| {
            let col = &self.binned[f * self.n..(f + 1) * self.n];
            for (&i, &(g, hh)) in idx.iter().zip(&ordered) {
                let b = &mut h[col[i as usize] as usize];
                b.g += g;
                b.h += hh;
                b.n += 1;
            }
        };
        // ponytail: fixed work threshold; tune if small-node thread overhead shows up.
        if idx.len() * self.edges.len() >= PAR_MIN_WORK {
            hist.par_chunks_mut(SLOTS).enumerate().for_each(fill);
        } else {
            hist.chunks_mut(SLOTS).enumerate().for_each(fill);
        }
        hist
    }

    fn best_split(&self, hist: &[HBin], g: f64, h: f64, n: u32) -> Option<SplitInfo> {
        let parent = self.score(g, h);
        let min_leaf = self.p.min_samples_leaf as u32;
        let min_h = self.p.min_hessian_in_leaf;
        let per_feature = |f: usize| {
            let bins = &hist[f * SLOTS..(f + 1) * SLOTS];
            let miss = bins[MISSING as usize];
            let n_value_bins = self.edges[f].len() + 1;
            let mut best: Option<SplitInfo> = None;
            for missing_left in [false, true] {
                if missing_left && miss.n == 0 {
                    break;
                }
                let (mut gl, mut hl, mut nl) = if missing_left {
                    (miss.g, miss.h, miss.n)
                } else {
                    (0.0, 0.0, 0)
                };
                for (b, bin) in bins.iter().enumerate().take(n_value_bins - 1) {
                    gl += bin.g;
                    hl += bin.h;
                    nl += bin.n;
                    let nr = n - nl;
                    if nl < min_leaf || hl < min_h {
                        continue;
                    }
                    if nr < min_leaf {
                        break;
                    }
                    let hr = h - hl;
                    if hr < min_h {
                        continue;
                    }
                    let gain = self.score(gl, hl) + self.score(g - gl, hr) - parent;
                    if gain > 1e-12 && best.is_none_or(|s| gain > s.gain) {
                        best = Some(SplitInfo {
                            gain,
                            feature: f,
                            bin: b as u8,
                            // No missing values seen here: send unseen NaN to the bigger child.
                            missing_left: if miss.n == 0 { nl >= nr } else { missing_left },
                            gl,
                            hl,
                        });
                    }
                }
            }
            best
        };
        let cmp = |a: &SplitInfo, b: &SplitInfo| {
            a.gain.total_cmp(&b.gain).then(b.feature.cmp(&a.feature))
        };
        // Split search is O(features * bins): only worth threads for wide data.
        if self.edges.len() >= PAR_MIN_FEATURES {
            (0..self.edges.len())
                .into_par_iter()
                .filter_map(per_feature)
                .max_by(cmp)
        } else {
            (0..self.edges.len()).filter_map(per_feature).max_by(cmp)
        }
    }

    /// Grow one leaf-wise tree on `rows`. Returns the tree, each leaf's rows + value,
    /// and the total gain contributed per feature.
    fn grow(
        &self,
        rows: Vec<u32>,
        grad: &[f64],
        hess: &[f64],
        importances: &mut [f64],
    ) -> (HistTree, Vec<(Vec<u32>, f64)>) {
        struct Open {
            node: usize,
            idx: Vec<u32>,
            hist: Vec<HBin>,
            g: f64,
            h: f64,
            depth: usize,
            split: Option<SplitInfo>,
        }

        let can_split = |depth: usize, n: usize| {
            self.p.max_depth.is_none_or(|d| depth < d) && n >= 2 * self.p.min_samples_leaf
        };

        let hist = self.build_hist(&rows, grad, hess);
        let (g, h) = hist[..SLOTS]
            .iter()
            .fold((0.0, 0.0), |(g, h), b| (g + b.g, h + b.h));
        let split = if can_split(0, rows.len()) {
            self.best_split(&hist, g, h, rows.len() as u32)
        } else {
            None
        };
        let mut nodes = vec![HistNode::Leaf { value: 0.0 }];
        let mut open = vec![Open {
            node: 0,
            idx: rows,
            hist,
            g,
            h,
            depth: 0,
            split,
        }];
        let mut n_leaves = 1;

        while n_leaves < self.p.max_leaf_nodes {
            let Some(pos) = open
                .iter()
                .enumerate()
                .filter_map(|(k, o)| o.split.map(|s| (k, s.gain, o.node)))
                .max_by(|a, b| a.1.total_cmp(&b.1).then(b.2.cmp(&a.2)))
                .map(|(k, _, _)| k)
            else {
                break;
            };
            let parent = open.swap_remove(pos);
            let s = parent.split.expect("selected candidate has a split");
            importances[s.feature] += s.gain;

            let col = &self.binned[s.feature * self.n..(s.feature + 1) * self.n];
            let goes_left = |i: &u32| {
                let b = col[*i as usize];
                if b == MISSING {
                    s.missing_left
                } else {
                    b <= s.bin
                }
            };
            let (left_idx, right_idx): (Vec<u32>, Vec<u32>) =
                parent.idx.iter().partition(|i| goes_left(i));

            let (small, large_is_left) = if left_idx.len() <= right_idx.len() {
                (&left_idx, false)
            } else {
                (&right_idx, true)
            };
            let small_hist = self.build_hist(small, grad, hess);
            let mut large_hist = parent.hist;
            for (l, s) in large_hist.iter_mut().zip(&small_hist) {
                l.g -= s.g;
                l.h -= s.h;
                l.n -= s.n;
            }
            let (left_hist, right_hist) = if large_is_left {
                (large_hist, small_hist)
            } else {
                (small_hist, large_hist)
            };

            let left_node = nodes.len();
            nodes.push(HistNode::Leaf { value: 0.0 });
            nodes.push(HistNode::Leaf { value: 0.0 });
            nodes[parent.node] = HistNode::Split {
                feature: s.feature,
                threshold: self.edges[s.feature][s.bin as usize],
                bin: s.bin,
                missing_left: s.missing_left,
                left: left_node as u32,
                right: left_node as u32 + 1,
            };

            let depth = parent.depth + 1;
            for (node, idx, hist, g, h) in [
                (left_node, left_idx, left_hist, s.gl, s.hl),
                (
                    left_node + 1,
                    right_idx,
                    right_hist,
                    parent.g - s.gl,
                    parent.h - s.hl,
                ),
            ] {
                let split = if can_split(depth, idx.len()) {
                    self.best_split(&hist, g, h, idx.len() as u32)
                } else {
                    None
                };
                open.push(Open {
                    node,
                    idx,
                    hist,
                    g,
                    h,
                    depth,
                    split,
                });
            }
            n_leaves += 1;
        }

        let leaves = open
            .into_iter()
            .map(|o| {
                let value = self.leaf_value(o.g, o.h);
                nodes[o.node] = HistNode::Leaf { value };
                (o.idx, value)
            })
            .collect();
        (HistTree { nodes }, leaves)
    }
}

// ---------------------------------------------------------------------------
// Shared boosting loop
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Objective {
    Regression(RegressionLoss),
    Binary,
    Softmax(usize),
}

impl Objective {
    fn n_outputs(self) -> usize {
        match self {
            Self::Softmax(k) => k,
            _ => 1,
        }
    }

    /// Fill `grad`/`hess` (layout `[k * n + i]`) for `rows` given raw scores (same layout).
    fn gradients(self, raw: &[f64], y: &[f64], rows: &[u32], grad: &mut [f64], hess: &mut [f64]) {
        let n = y.len();
        match self {
            Self::Regression(loss) => {
                for &i in rows {
                    let i = i as usize;
                    let r = raw[i] - y[i];
                    grad[i] = match loss {
                        RegressionLoss::SquaredError => r,
                        RegressionLoss::Huber { delta } => r.clamp(-delta, delta),
                    };
                    hess[i] = 1.0;
                }
            }
            Self::Binary => {
                for &i in rows {
                    let i = i as usize;
                    let p = sigmoid(raw[i]);
                    grad[i] = p - y[i];
                    hess[i] = (p * (1.0 - p)).max(1e-16);
                }
            }
            Self::Softmax(k) => {
                let mut scores = vec![0.0; k];
                for &i in rows {
                    let i = i as usize;
                    for (c, s) in scores.iter_mut().enumerate() {
                        *s = raw[c * n + i];
                    }
                    let p = softmax(&scores);
                    for (c, &pc) in p.iter().enumerate() {
                        let target = if y[i] as usize == c { 1.0 } else { 0.0 };
                        grad[c * n + i] = pc - target;
                        hess[c * n + i] = (pc * (1.0 - pc)).max(1e-16);
                    }
                }
            }
        }
    }

    fn loss(self, raw: &[f64], y: &[f64], rows: &[u32]) -> f64 {
        let n = y.len();
        let total: f64 = rows
            .iter()
            .map(|&i| {
                let i = i as usize;
                match self {
                    Self::Regression(RegressionLoss::SquaredError) => (raw[i] - y[i]).powi(2),
                    Self::Regression(RegressionLoss::Huber { delta }) => {
                        let r = (raw[i] - y[i]).abs();
                        if r <= delta {
                            0.5 * r * r
                        } else {
                            delta * (r - 0.5 * delta)
                        }
                    }
                    Self::Binary => {
                        let p = sigmoid(raw[i]).clamp(1e-15, 1.0 - 1e-15);
                        -(y[i] * p.ln() + (1.0 - y[i]) * (1.0 - p).ln())
                    }
                    Self::Softmax(k) => {
                        let scores: Vec<f64> = (0..k).map(|c| raw[c * n + i]).collect();
                        -softmax(&scores)[y[i] as usize].max(1e-15).ln()
                    }
                }
            })
            .sum();
        total / rows.len() as f64
    }
}

/// Fitted ensemble shared by both estimators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct HistEnsemble {
    n_features: usize,
    init: Vec<f64>,
    /// `stages[iter][k]`: one tree per output per iteration.
    stages: Vec<Vec<HistTree>>,
    feature_importances: Vec<f64>,
}

impl HistEnsemble {
    fn fit(
        p: &HistParams,
        objective: Objective,
        x: &Array2<f64>,
        y: &[f64],
        init: impl Fn(&[u32]) -> Vec<f64>,
    ) -> Self {
        let (n, n_features) = x.dim();
        let k = objective.n_outputs();
        let mut rng = ChaCha8Rng::seed_from_u64(p.seed);
        let (train, val) = if p.early_stopping_rounds.is_some() && n >= 20 {
            split_train_val(n, p.validation_fraction, &mut rng)
        } else {
            ((0..n).collect(), Vec::new())
        };
        let mapper = BinMapper::fit(x, &train, p.max_bins);
        let binned = mapper.transform(x);
        let train: Vec<u32> = train.into_iter().map(|i| i as u32).collect();
        let val: Vec<u32> = val.into_iter().map(|i| i as u32).collect();

        let init = init(&train);
        let mut raw = vec![0.0; k * n];
        for (c, &v) in init.iter().enumerate() {
            raw[c * n..(c + 1) * n].fill(v);
        }
        let mut grad = vec![0.0; k * n];
        let mut hess = vec![0.0; k * n];
        let mut importances = vec![0.0; n_features];
        let grower = Grower {
            p,
            binned: &binned,
            n,
            edges: &mapper.edges,
        };

        let mut stages: Vec<Vec<HistTree>> = Vec::with_capacity(p.max_iter);
        let (mut best_loss, mut best_len, mut stale) = (f64::INFINITY, 0usize, 0usize);
        for _ in 0..p.max_iter {
            objective.gradients(&raw, y, &train, &mut grad, &mut hess);
            let mut stage = Vec::with_capacity(k);
            for c in 0..k {
                let (tree, leaves) = grower.grow(
                    train.clone(),
                    &grad[c * n..(c + 1) * n],
                    &hess[c * n..(c + 1) * n],
                    &mut importances,
                );
                let raw_c = &mut raw[c * n..(c + 1) * n];
                for (idx, value) in leaves {
                    for i in idx {
                        raw_c[i as usize] += value;
                    }
                }
                for &i in &val {
                    raw_c[i as usize] += tree.predict_binned(&binned, n, i as usize);
                }
                stage.push(tree);
            }
            stages.push(stage);

            if let Some(patience) = p.early_stopping_rounds
                && !val.is_empty()
            {
                let loss = objective.loss(&raw, y, &val);
                if loss + 1e-7 < best_loss {
                    (best_loss, best_len, stale) = (loss, stages.len(), 0);
                } else {
                    stale += 1;
                    if stale >= patience {
                        stages.truncate(best_len.max(1));
                        break;
                    }
                }
            }
        }

        let total: f64 = importances.iter().sum();
        if total > 0.0 {
            for v in &mut importances {
                *v /= total;
            }
        }
        Self {
            n_features,
            init,
            stages,
            feature_importances: importances,
        }
    }

    fn check(&self, n_features: usize) -> Result<()> {
        if n_features == self.n_features {
            Ok(())
        } else {
            Err(MlError::ShapeMismatch(format!(
                "HistGradientBoosting expected {} features, got {n_features}",
                self.n_features
            )))
        }
    }

    /// Raw scores for one row (`init + sum of tree outputs`), one per output.
    fn raw_row<R: Index<usize, Output = f64> + ?Sized>(&self, row: &R) -> Vec<f64> {
        let mut raw = self.init.clone();
        for stage in &self.stages {
            for (r, tree) in raw.iter_mut().zip(stage) {
                *r += tree.predict(row);
            }
        }
        raw
    }

    fn raw_batch(&self, x: &Array2<f64>) -> Result<Vec<Vec<f64>>> {
        self.check(x.ncols())?;
        Ok((0..x.nrows())
            .into_par_iter()
            .map(|r| {
                let row: ArrayView1<f64> = x.row(r);
                self.raw_row(&row)
            })
            .collect())
    }
}

// ---------------------------------------------------------------------------
// Regressor
// ---------------------------------------------------------------------------

/// Histogram-based gradient boosting regressor (`SquaredError` or `Huber` loss).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistGradientBoostingRegressor {
    params: HistParams,
    loss: RegressionLoss,
}

impl Default for HistGradientBoostingRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl HistGradientBoostingRegressor {
    /// Defaults mirror scikit-learn: `max_iter = 100`, `learning_rate = 0.1`,
    /// `max_leaf_nodes = 31`, `min_samples_leaf = 20`, `max_bins = 255`.
    pub fn new() -> Self {
        Self {
            params: HistParams::default(),
            loss: RegressionLoss::SquaredError,
        }
    }

    /// Loss function (`SquaredError` or `Huber`).
    pub fn loss(mut self, loss: RegressionLoss) -> Self {
        self.loss = loss;
        self
    }

    hist_builder_methods!();
}

/// Fitted [`HistGradientBoostingRegressor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedHistGradientBoostingRegressor {
    model: HistEnsemble,
}

impl FittedHistGradientBoostingRegressor {
    /// Boosting iterations retained (may be `< max_iter` with early stopping).
    pub fn n_iter(&self) -> usize {
        self.model.stages.len()
    }

    /// Gain-based feature importances summing to `1.0`.
    pub fn feature_importances(&self) -> &[f64] {
        &self.model.feature_importances
    }
}

impl Fit<Array2<f64>, Array1<f64>> for HistGradientBoostingRegressor {
    type Fitted = FittedHistGradientBoostingRegressor;

    fn fit(&self, x: &Array2<f64>, y: &Array1<f64>) -> Result<Self::Fitted> {
        self.params.validate(x.nrows(), x.ncols(), y.len())?;
        if y.iter().any(|v| !v.is_finite()) {
            return Err(MlError::InvalidData(
                "y contains NaN or infinite values".to_owned(),
            ));
        }
        if let RegressionLoss::Huber { delta } = self.loss
            && delta.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        {
            return Err(MlError::invalid_param("delta", "Huber delta must be > 0.0"));
        }
        let y = y.to_vec();
        let model = HistEnsemble::fit(
            &self.params,
            Objective::Regression(self.loss),
            x,
            &y,
            |rows| vec![rows.iter().map(|&i| y[i as usize]).sum::<f64>() / rows.len() as f64],
        );
        Ok(FittedHistGradientBoostingRegressor { model })
    }
}

impl Predict<Array2<f64>> for FittedHistGradientBoostingRegressor {
    type Output = Array1<f64>;

    fn predict(&self, x: &Array2<f64>) -> Result<Self::Output> {
        Ok(self.model.raw_batch(x)?.into_iter().map(|r| r[0]).collect())
    }
}

impl PredictOne<[f64]> for FittedHistGradientBoostingRegressor {
    type Output = f64;

    fn predict_one(&self, row: &[f64]) -> Result<f64> {
        self.model.check(row.len())?;
        Ok(self.model.raw_row(row)[0])
    }
}

// ---------------------------------------------------------------------------
// Classifier
// ---------------------------------------------------------------------------

/// Histogram-based gradient boosting classifier (binary log-loss or multiclass softmax).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistGradientBoostingClassifier {
    params: HistParams,
}

impl Default for HistGradientBoostingClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl HistGradientBoostingClassifier {
    /// Defaults mirror scikit-learn's `HistGradientBoostingClassifier`.
    pub fn new() -> Self {
        Self {
            params: HistParams::default(),
        }
    }

    hist_builder_methods!();
}

/// Fitted [`HistGradientBoostingClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedHistGradientBoostingClassifier {
    model: HistEnsemble,
    classes: Vec<usize>,
}

impl FittedHistGradientBoostingClassifier {
    /// Sorted unique classes observed during training.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// Boosting iterations retained.
    pub fn n_iter(&self) -> usize {
        self.model.stages.len()
    }

    /// Gain-based feature importances summing to `1.0`.
    pub fn feature_importances(&self) -> &[f64] {
        &self.model.feature_importances
    }

    fn proba(&self, raw: &[f64]) -> Vec<f64> {
        if self.classes.len() == 2 {
            let p = sigmoid(raw[0]);
            vec![1.0 - p, p]
        } else {
            softmax(raw)
        }
    }

    fn argmax(&self, proba: &[f64]) -> usize {
        let best = proba
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .map_or(0, |(k, _)| k);
        self.classes[best]
    }
}

impl Fit<Array2<f64>, Array1<usize>> for HistGradientBoostingClassifier {
    type Fitted = FittedHistGradientBoostingClassifier;

    fn fit(&self, x: &Array2<f64>, y: &Array1<usize>) -> Result<Self::Fitted> {
        self.params.validate(x.nrows(), x.ncols(), y.len())?;
        let classes: Vec<usize> = y
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if classes.len() < 2 {
            return Err(MlError::InvalidData(
                "HistGradientBoostingClassifier requires at least 2 distinct classes".to_owned(),
            ));
        }
        let y_enc: Vec<f64> = y
            .iter()
            .map(|c| classes.binary_search(c).expect("class present") as f64)
            .collect();
        let k = classes.len();
        let objective = if k == 2 {
            Objective::Binary
        } else {
            Objective::Softmax(k)
        };
        let model = HistEnsemble::fit(&self.params, objective, x, &y_enc, |rows| {
            let mut counts = vec![0.0; k];
            for &i in rows {
                counts[y_enc[i as usize] as usize] += 1.0;
            }
            let total = rows.len() as f64;
            if k == 2 {
                let p = (counts[1] / total).clamp(1e-6, 1.0 - 1e-6);
                vec![(p / (1.0 - p)).ln()]
            } else {
                counts.iter().map(|c| (c / total).max(1e-6).ln()).collect()
            }
        });
        Ok(FittedHistGradientBoostingClassifier { model, classes })
    }
}

impl Predict<Array2<f64>> for FittedHistGradientBoostingClassifier {
    type Output = Array1<usize>;

    fn predict(&self, x: &Array2<f64>) -> Result<Self::Output> {
        Ok(self
            .model
            .raw_batch(x)?
            .iter()
            .map(|raw| self.argmax(&self.proba(raw)))
            .collect())
    }
}

impl PredictProba<Array2<f64>> for FittedHistGradientBoostingClassifier {
    fn predict_proba(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        let raw = self.model.raw_batch(x)?;
        let k = self.classes.len();
        let mut out = Array2::zeros((raw.len(), k));
        for (r, scores) in raw.iter().enumerate() {
            for (c, p) in self.proba(scores).into_iter().enumerate() {
                out[(r, c)] = p;
            }
        }
        Ok(out)
    }
}

impl PredictOne<[f64]> for FittedHistGradientBoostingClassifier {
    type Output = usize;

    fn predict_one(&self, row: &[f64]) -> Result<usize> {
        self.model.check(row.len())?;
        Ok(self.argmax(&self.proba(&self.model.raw_row(row))))
    }
}

impl FeatureImportances for FittedHistGradientBoostingRegressor {
    fn importance_scores(&self) -> Vec<f64> {
        self.feature_importances().to_vec()
    }
}

impl FeatureImportances for FittedHistGradientBoostingClassifier {
    fn importance_scores(&self) -> Vec<f64> {
        self.feature_importances().to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn friedman(n: usize) -> (Array2<f64>, Array1<f64>) {
        let x = Array2::from_shape_fn((n, 5), |(i, j)| {
            ((i * 7919 + j * 104_729) % 1000) as f64 / 1000.0
        });
        let y = x
            .rows()
            .into_iter()
            .map(|r| {
                10.0 * (std::f64::consts::PI * r[0] * r[1]).sin()
                    + 20.0 * (r[2] - 0.5).powi(2)
                    + 10.0 * r[3]
                    + 5.0 * r[4]
            })
            .collect();
        (x, y)
    }

    fn r2(y: &Array1<f64>, p: &Array1<f64>) -> f64 {
        let mean = y.mean().unwrap();
        1.0 - (y - p).mapv(|v| v * v).sum() / y.mapv(|v| (v - mean).powi(2)).sum()
    }

    #[test]
    fn regressor_fits_friedman_and_predict_one_matches() {
        let (x, y) = friedman(2000);
        let model = HistGradientBoostingRegressor::new()
            .max_iter(200)
            .fit(&x, &y)
            .unwrap();
        let pred = model.predict(&x).unwrap();
        assert!(r2(&y, &pred) > 0.95, "r2 = {}", r2(&y, &pred));
        let row = x.row(7).to_vec();
        assert!((model.predict_one(&row).unwrap() - pred[7]).abs() < 1e-12);
        let imp = model.feature_importances();
        assert!((imp.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn learns_from_missing_values() {
        // y depends only on whether feature 0 is missing.
        let n = 400;
        let mut x = Array2::from_shape_fn((n, 2), |(i, j)| (i * (j + 1)) as f64);
        let mut y = Array1::zeros(n);
        for i in (0..n).step_by(3) {
            x[(i, 0)] = f64::NAN;
            y[i] = 5.0;
        }
        let model = HistGradientBoostingRegressor::new()
            .max_iter(50)
            .fit(&x, &y)
            .unwrap();
        let pred = model.predict(&x).unwrap();
        assert!(r2(&y, &pred) > 0.99);
        assert!(model.predict_one(&[f64::NAN, 3.0]).unwrap() > 4.5);
    }

    #[test]
    fn classifier_binary_and_multiclass() {
        let n = 600;
        let x = Array2::from_shape_fn((n, 3), |(i, j)| ((i * (31 + j * 17)) % 97) as f64);
        let y2: Array1<usize> = x.column(0).mapv(|v| usize::from(v > 48.0));
        let y3: Array1<usize> = x.column(1).mapv(|v| (v / 33.0) as usize + 10);
        for y in [y2, y3] {
            let model = HistGradientBoostingClassifier::new()
                .max_iter(60)
                .l2_regularization(1.0)
                .fit(&x, &y)
                .unwrap();
            let pred = model.predict(&x).unwrap();
            let acc = pred.iter().zip(&y).filter(|(a, b)| a == b).count() as f64 / n as f64;
            assert!(acc > 0.98, "acc = {acc}");
            let proba = model.predict_proba(&x).unwrap();
            assert_eq!(proba.ncols(), model.classes().len());
            assert!((proba.row(0).sum() - 1.0).abs() < 1e-9);
            assert_eq!(model.predict_one(&x.row(5).to_vec()).unwrap(), pred[5]);
        }
    }

    #[test]
    fn early_stopping_and_regularization() {
        let (x, y) = friedman(1000);
        let model = HistGradientBoostingRegressor::new()
            .max_iter(1000)
            .learning_rate(0.3)
            .l1_regularization(0.5)
            .early_stopping(5, 0.2)
            .fit(&x, &y)
            .unwrap();
        assert!(model.n_iter() < 1000);
        assert!(
            HistGradientBoostingRegressor::new()
                .max_bins(1)
                .fit(&x, &y)
                .is_err()
        );
    }

    #[test]
    fn serde_roundtrip() {
        let (x, y) = friedman(300);
        let model = HistGradientBoostingRegressor::new()
            .max_iter(10)
            .fit(&x, &y)
            .unwrap();
        let json = serde_json::to_string(&model).unwrap();
        let back: FittedHistGradientBoostingRegressor = serde_json::from_str(&json).unwrap();
        let (a, b) = (back.predict(&x).unwrap(), model.predict(&x).unwrap());
        assert!(a.iter().zip(&b).all(|(u, v)| (u - v).abs() < 1e-9));
    }
}
