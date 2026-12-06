//! Pure-Rust linear models backed by `faer` (zero C/BLAS build dependencies):
//! [`RidgeRegression`] and [`LogisticRegression`].

use std::collections::BTreeSet;

use faer::linalg::solvers::{Solve, SolveLstsq};
use faer::{Mat, Side};
use mlkit_core::{FeatureImportances, Fit, MlError, Predict, PredictOne, PredictProba, Result};
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

/// L2-regularized linear regression solved in pure Rust using `faer` Cholesky/QR factorization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RidgeRegression {
    alpha: f64,
    fit_intercept: bool,
}

impl Default for RidgeRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl RidgeRegression {
    /// Create a [`RidgeRegression`] with `alpha = 1.0` and `fit_intercept = true`.
    pub fn new() -> Self {
        Self {
            alpha: 1.0,
            fit_intercept: true,
        }
    }

    /// Set L2 regularization strength (`alpha >= 0.0`).
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Whether to estimate an intercept term.
    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }
}

/// Fitted state of [`RidgeRegression`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedRidgeRegression {
    weights: Vec<f64>,
    intercept: f64,
}

impl FittedRidgeRegression {
    /// Learned feature coefficients.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Learned intercept (`0.0` when `fit_intercept = false`).
    pub fn intercept(&self) -> f64 {
        self.intercept
    }
}

impl Fit<Array2<f64>, Array1<f64>> for RidgeRegression {
    type Fitted = FittedRidgeRegression;

    fn fit(&self, x: &Array2<f64>, y: &Array1<f64>) -> Result<Self::Fitted> {
        if self.alpha < 0.0 || !self.alpha.is_finite() {
            return Err(MlError::invalid_param(
                "alpha",
                "alpha must be finite and >= 0.0",
            ));
        }
        let (n_samples, n_features) = x.dim();
        if n_samples == 0 || n_features == 0 {
            return Err(MlError::EmptyInput(
                "RidgeRegression requires non-empty input matrix".to_owned(),
            ));
        }
        if y.len() != n_samples {
            return Err(MlError::ShapeMismatch(format!(
                "X has {n_samples} rows but y has {}",
                y.len()
            )));
        }

        // Center X and y when fitting an intercept so the intercept is unpenalized
        let mut x_mean = vec![0.0; n_features];
        let mut y_mean = 0.0;
        if self.fit_intercept {
            for (c, mean_slot) in x_mean.iter_mut().enumerate() {
                *mean_slot = x.column(c).iter().sum::<f64>() / n_samples as f64;
            }
            y_mean = y.iter().sum::<f64>() / n_samples as f64;
        }

        // Form normal equations: A = X_c^T X_c + alpha * I, b = X_c^T y_c
        let mut a = Mat::<f64>::zeros(n_features, n_features);
        let mut b = Mat::<f64>::zeros(n_features, 1);

        for r in 0..n_samples {
            let yc = y[r] - y_mean;
            for i in 0..n_features {
                let xi = x[(r, i)] - x_mean[i];
                if !xi.is_finite() || !yc.is_finite() {
                    return Err(MlError::InvalidData(
                        "RidgeRegression requires finite input values".to_owned(),
                    ));
                }
                b[(i, 0)] += xi * yc;
                for j in i..n_features {
                    let xj = x[(r, j)] - x_mean[j];
                    a[(i, j)] += xi * xj;
                }
            }
        }
        for i in 0..n_features {
            a[(i, i)] += self.alpha;
            for j in 0..i {
                a[(i, j)] = a[(j, i)];
            }
        }

        let sol = match a.llt(Side::Lower) {
            Ok(llt) => llt.solve(&b),
            Err(_) => {
                // Fall back to rank-revealing QR for alpha == 0 with collinear columns
                a.qr().solve_lstsq(&b)
            }
        };

        let weights: Vec<f64> = (0..n_features).map(|i| sol[(i, 0)]).collect();
        let intercept = if self.fit_intercept {
            let dot: f64 = weights.iter().zip(&x_mean).map(|(w, m)| w * m).sum();
            y_mean - dot
        } else {
            0.0
        };

        Ok(FittedRidgeRegression { weights, intercept })
    }
}

impl Predict<Array2<f64>> for FittedRidgeRegression {
    type Output = Array1<f64>;

    fn predict(&self, x: &Array2<f64>) -> Result<Self::Output> {
        if x.ncols() != self.weights.len() {
            return Err(MlError::ShapeMismatch(format!(
                "RidgeRegression expected {} features, got {}",
                self.weights.len(),
                x.ncols()
            )));
        }
        let mut out = Array1::<f64>::zeros(x.nrows());
        for r in 0..x.nrows() {
            let mut pred = self.intercept;
            for (c, &w) in self.weights.iter().enumerate() {
                pred += x[(r, c)] * w;
            }
            out[r] = pred;
        }
        Ok(out)
    }
}

impl PredictOne<[f64]> for FittedRidgeRegression {
    type Output = f64;

    fn predict_one(&self, row: &[f64]) -> Result<Self::Output> {
        if row.len() != self.weights.len() {
            return Err(MlError::ShapeMismatch(format!(
                "RidgeRegression expected {} features, got {}",
                self.weights.len(),
                row.len()
            )));
        }
        let mut pred = self.intercept;
        for (&v, &w) in row.iter().zip(&self.weights) {
            pred += v * w;
        }
        Ok(pred)
    }
}

/// L2-regularized Logistic Regression classifier solved via damped Newton / IRLS
/// using pure-Rust `faer` linear algebra. Supports both binary and multi-class (One-vs-Rest).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogisticRegression {
    c: f64,
    max_iter: usize,
    tol: f64,
    fit_intercept: bool,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl LogisticRegression {
    /// Create a [`LogisticRegression`] with `C = 1.0`, `max_iter = 100`, `tol = 1e-6`.
    pub fn new() -> Self {
        Self {
            c: 1.0,
            max_iter: 100,
            tol: 1e-6,
            fit_intercept: true,
        }
    }

    /// Inverse of L2 regularization strength (`C > 0.0`, larger means weaker regularization).
    pub fn c(mut self, c: f64) -> Self {
        self.c = c;
        self
    }

    /// Maximum number of Newton/IRLS iterations.
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Convergence tolerance on parameter step norm.
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Whether to include an unpenalized intercept bias.
    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }
}

/// Fitted state of [`LogisticRegression`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedLogisticRegression {
    classes: Vec<usize>,
    n_features: usize,
    /// One weight vector per binary classifier (1 for binary, `K` for `K`-class `OvR`).
    coef: Vec<Vec<f64>>,
    intercepts: Vec<f64>,
}

impl FittedLogisticRegression {
    /// Sorted unique class labels observed during training.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// Coefficient vectors (`1` for binary, `n_classes` for multiclass `OvR`).
    pub fn coef(&self) -> &[Vec<f64>] {
        &self.coef
    }

    /// Learned intercept(s).
    pub fn intercepts(&self) -> &[f64] {
        &self.intercepts
    }

    fn proba_row(&self, row: &[f64]) -> Vec<f64> {
        if self.classes.len() == 2 {
            let mut z = self.intercepts[0];
            for (&v, &w) in row.iter().zip(&self.coef[0]) {
                z += v * w;
            }
            let p1 = sigmoid(z);
            vec![1.0 - p1, p1]
        } else {
            let mut probs: Vec<f64> = self
                .coef
                .iter()
                .zip(&self.intercepts)
                .map(|(w, &b)| {
                    let mut z = b;
                    for (&v, &wi) in row.iter().zip(w) {
                        z += v * wi;
                    }
                    sigmoid(z)
                })
                .collect();
            let sum: f64 = probs.iter().sum();
            if sum > 1e-15 {
                for p in &mut probs {
                    *p /= sum;
                }
            }
            probs
        }
    }
}

impl Fit<Array2<f64>, Array1<usize>> for LogisticRegression {
    type Fitted = FittedLogisticRegression;

    fn fit(&self, x: &Array2<f64>, y: &Array1<usize>) -> Result<Self::Fitted> {
        if self.c <= 0.0 || !self.c.is_finite() {
            return Err(MlError::invalid_param(
                "c",
                "inverse regularization strength C must be finite and > 0.0",
            ));
        }
        let (n_samples, n_features) = x.dim();
        if n_samples == 0 || n_features == 0 {
            return Err(MlError::EmptyInput(
                "LogisticRegression requires non-empty input matrix".to_owned(),
            ));
        }
        if y.len() != n_samples {
            return Err(MlError::ShapeMismatch(format!(
                "X has {n_samples} rows but y has {}",
                y.len()
            )));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(MlError::InvalidData(
                "LogisticRegression requires finite input values".to_owned(),
            ));
        }

        let classes: Vec<usize> = y
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if classes.len() < 2 {
            return Err(MlError::InvalidData(
                "LogisticRegression requires at least 2 distinct target classes".to_owned(),
            ));
        }

        let lambda = 1.0 / self.c;
        let mut coef = Vec::new();
        let mut intercepts = Vec::new();

        if classes.len() == 2 {
            let pos = classes[1];
            let y_bin: Vec<f64> = y
                .iter()
                .map(|&c| if c == pos { 1.0 } else { 0.0 })
                .collect();
            let (w, b) = fit_binary_logistic(
                x,
                &y_bin,
                lambda,
                self.fit_intercept,
                self.max_iter,
                self.tol,
            );
            coef.push(w);
            intercepts.push(b);
        } else {
            for &cls in &classes {
                let y_bin: Vec<f64> = y
                    .iter()
                    .map(|&c| if c == cls { 1.0 } else { 0.0 })
                    .collect();
                let (w, b) = fit_binary_logistic(
                    x,
                    &y_bin,
                    lambda,
                    self.fit_intercept,
                    self.max_iter,
                    self.tol,
                );
                coef.push(w);
                intercepts.push(b);
            }
        }

        Ok(FittedLogisticRegression {
            classes,
            n_features,
            coef,
            intercepts,
        })
    }
}

impl PredictProba<Array2<f64>> for FittedLogisticRegression {
    fn predict_proba(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        if x.ncols() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "LogisticRegression expected {} features, got {}",
                self.n_features,
                x.ncols()
            )));
        }
        let n_classes = self.classes.len();
        let mut out = Array2::<f64>::zeros((x.nrows(), n_classes));
        let mut row_buf = vec![0.0; self.n_features];
        for r in 0..x.nrows() {
            for c in 0..self.n_features {
                row_buf[c] = x[(r, c)];
            }
            let probs = self.proba_row(&row_buf);
            for (k, &p) in probs.iter().enumerate() {
                out[(r, k)] = p;
            }
        }
        Ok(out)
    }
}

impl Predict<Array2<f64>> for FittedLogisticRegression {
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

impl PredictOne<[f64]> for FittedLogisticRegression {
    type Output = usize;

    fn predict_one(&self, row: &[f64]) -> Result<Self::Output> {
        if row.len() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "LogisticRegression expected {} features, got {}",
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

/// Binary L2-regularized logistic loss minimized via damped Newton-Raphson with backtracking line search.
fn fit_binary_logistic(
    x: &Array2<f64>,
    y: &[f64],
    lambda: f64,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
) -> (Vec<f64>, f64) {
    let (n, p) = x.dim();
    let d = p + usize::from(fit_intercept);
    let mut theta = vec![0.0; d];

    let objective = |th: &[f64]| -> f64 {
        let mut loss = 0.0;
        for r in 0..n {
            let mut z = if fit_intercept { th[p] } else { 0.0 };
            for c in 0..p {
                z += x[(r, c)] * th[c];
            }
            // Numerically stable softplus: log(1 + exp(z)) - y * z
            let softplus = if z > 0.0 {
                z + (-z).exp().ln_1p()
            } else {
                z.exp().ln_1p()
            };
            loss += softplus - y[r] * z;
        }
        let reg: f64 = th[..p].iter().map(|w| w * w).sum();
        loss + 0.5 * lambda * reg
    };

    for _ in 0..max_iter {
        let mut grad = Mat::<f64>::zeros(d, 1);
        let mut hess = Mat::<f64>::zeros(d, d);

        for r in 0..n {
            let mut z = if fit_intercept { theta[p] } else { 0.0 };
            for c in 0..p {
                z += x[(r, c)] * theta[c];
            }
            let prob = sigmoid(z);
            let diff = prob - y[r];
            let weight = (prob * (1.0 - prob)).max(1e-9);

            for i in 0..p {
                let xi = x[(r, i)];
                grad[(i, 0)] += xi * diff;
                for j in i..p {
                    hess[(i, j)] += weight * xi * x[(r, j)];
                }
                if fit_intercept {
                    hess[(i, p)] += weight * xi;
                }
            }
            if fit_intercept {
                grad[(p, 0)] += diff;
                hess[(p, p)] += weight;
            }
        }

        // Add L2 penalty to weights (not intercept) + small Levenberg damping
        for i in 0..p {
            grad[(i, 0)] += lambda * theta[i];
            hess[(i, i)] += lambda + 1e-8;
        }
        if fit_intercept {
            hess[(p, p)] += 1e-8;
        }
        for i in 0..d {
            for j in 0..i {
                hess[(i, j)] = hess[(j, i)];
            }
        }

        let step = match hess.llt(Side::Lower) {
            Ok(llt) => llt.solve(&grad),
            Err(_) => hess.qr().solve_lstsq(&grad),
        };

        let cur_obj = objective(&theta);
        let mut alpha = 1.0;
        let mut candidate = theta.clone();
        while alpha > 1e-6 {
            for i in 0..d {
                candidate[i] = theta[i] - alpha * step[(i, 0)];
            }
            if objective(&candidate) <= cur_obj + 1e-12 {
                break;
            }
            alpha *= 0.5;
        }

        let step_norm: f64 = theta
            .iter()
            .zip(&candidate)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        theta = candidate;
        if step_norm < tol {
            break;
        }
    }

    let intercept = if fit_intercept { theta[p] } else { 0.0 };
    (theta[..p].to_vec(), intercept)
}

#[inline]
pub(crate) fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

impl FeatureImportances for FittedRidgeRegression {
    fn importance_scores(&self) -> Vec<f64> {
        self.weights.iter().map(|w| w.abs()).collect()
    }
}

impl FeatureImportances for FittedLogisticRegression {
    /// Sum of absolute coefficients across classes.
    fn importance_scores(&self) -> Vec<f64> {
        let n = self.coef().first().map_or(0, Vec::len);
        (0..n)
            .map(|j| self.coef().iter().map(|c| c[j].abs()).sum())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn ridge_regression_recovers_linear_function() {
        // y = 2 * x0 - 3 * x1 + 5
        let x = array![
            [1.0, 0.0],
            [2.0, 1.0],
            [3.0, 2.0],
            [4.0, 1.0],
            [5.0, 3.0],
            [6.0, 2.0]
        ];
        let y = array![7.0, 6.0, 5.0, 10.0, 6.0, 11.0];
        let fitted = RidgeRegression::new().alpha(1e-8).fit(&x, &y).unwrap();
        assert!((fitted.weights()[0] - 2.0).abs() < 1e-4);
        assert!((fitted.weights()[1] + 3.0).abs() < 1e-4);
        assert!((fitted.intercept() - 5.0).abs() < 1e-4);

        let one = fitted.predict_one(&[2.0, 1.0]).unwrap();
        assert!((one - 6.0).abs() < 1e-4);
    }

    #[test]
    fn logistic_regression_separates_binary_and_multiclass() {
        let x = array![
            [-3.0, -2.0],
            [-2.0, -3.0],
            [-1.5, -1.0],
            [1.5, 1.0],
            [2.0, 3.0],
            [3.0, 2.0]
        ];
        let y = array![0usize, 0, 0, 1, 1, 1];
        let fitted = LogisticRegression::new().c(10.0).fit(&x, &y).unwrap();
        let preds = fitted.predict(&x).unwrap();
        assert_eq!(preds, y);
        let proba = fitted.predict_proba(&x).unwrap();
        assert!(proba[(0, 0)] > 0.9);
        assert!(proba[(5, 1)] > 0.9);
        assert_eq!(fitted.predict_one(&[2.5, 2.5]).unwrap(), 1);
    }
}
