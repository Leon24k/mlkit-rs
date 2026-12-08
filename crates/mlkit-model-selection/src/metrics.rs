//! Classification and regression evaluation metrics matching `scikit-learn` conventions.

use std::collections::BTreeSet;

use mlkit_core::{MlError, Result};
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Regression metrics
// ---------------------------------------------------------------------------

/// Mean Squared Error (MSE).
pub fn mse(y_true: &Array1<f64>, y_pred: &Array1<f64>) -> Result<f64> {
    check_len(y_true.len(), y_pred.len())?;
    let sum: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    Ok(sum / y_true.len() as f64)
}

/// Root Mean Squared Error (RMSE).
pub fn rmse(y_true: &Array1<f64>, y_pred: &Array1<f64>) -> Result<f64> {
    Ok(mse(y_true, y_pred)?.sqrt())
}

/// Mean Absolute Error (MAE).
pub fn mae(y_true: &Array1<f64>, y_pred: &Array1<f64>) -> Result<f64> {
    check_len(y_true.len(), y_pred.len())?;
    let sum: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    Ok(sum / y_true.len() as f64)
}

/// Coefficient of determination ($R^2$).
pub fn r2_score(y_true: &Array1<f64>, y_pred: &Array1<f64>) -> Result<f64> {
    check_len(y_true.len(), y_pred.len())?;
    let mean = y_true.iter().sum::<f64>() / y_true.len() as f64;
    let ss_res: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    let ss_tot: f64 = y_true.iter().map(|a| (a - mean).powi(2)).sum();
    if ss_tot <= 1e-15 {
        return Ok(if ss_res <= 1e-15 { 1.0 } else { 0.0 });
    }
    Ok(1.0 - ss_res / ss_tot)
}

/// Mean Absolute Percentage Error (MAPE), clamping near-zero denominators to `1e-12`.
pub fn mape(y_true: &Array1<f64>, y_pred: &Array1<f64>) -> Result<f64> {
    check_len(y_true.len(), y_pred.len())?;
    let sum: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(a, b)| (a - b).abs() / a.abs().max(1e-12))
        .sum();
    Ok(sum / y_true.len() as f64)
}

/// Regression scorer enum where **higher values are always better** (loss metrics are negated),
/// matching `scikit-learn` scoring conventions for `GridSearchCV`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RegressionMetric {
    /// Coefficient of determination ($R^2$).
    R2,
    /// Negative Mean Squared Error (`-MSE`).
    NegMse,
    /// Negative Root Mean Squared Error (`-RMSE`).
    NegRmse,
    /// Negative Mean Absolute Error (`-MAE`).
    NegMae,
}

impl RegressionMetric {
    /// Compute higher-is-better score.
    pub fn score(self, y_true: &Array1<f64>, y_pred: &Array1<f64>) -> Result<f64> {
        match self {
            Self::R2 => r2_score(y_true, y_pred),
            Self::NegMse => Ok(-mse(y_true, y_pred)?),
            Self::NegRmse => Ok(-rmse(y_true, y_pred)?),
            Self::NegMae => Ok(-mae(y_true, y_pred)?),
        }
    }
}

// ---------------------------------------------------------------------------
// Classification metrics
// ---------------------------------------------------------------------------

/// Classification accuracy (`correct / total`).
pub fn accuracy(y_true: &Array1<usize>, y_pred: &Array1<usize>) -> Result<f64> {
    check_len(y_true.len(), y_pred.len())?;
    let correct = y_true
        .iter()
        .zip(y_pred.iter())
        .filter(|(a, b)| a == b)
        .count();
    Ok(correct as f64 / y_true.len() as f64)
}

/// Confusion matrix of shape `(n_classes, n_classes)` where rows are true classes
/// and columns are predicted classes (classes ordered by sorted distinct labels).
pub fn confusion_matrix(
    y_true: &Array1<usize>,
    y_pred: &Array1<usize>,
) -> Result<(Vec<usize>, Array2<usize>)> {
    check_len(y_true.len(), y_pred.len())?;
    let classes: Vec<usize> = y_true
        .iter()
        .chain(y_pred.iter())
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let k = classes.len();
    let mut mat = Array2::<usize>::zeros((k, k));
    for (&t, &p) in y_true.iter().zip(y_pred.iter()) {
        let ti = classes.binary_search(&t).expect("class present");
        let pi = classes.binary_search(&p).expect("class present");
        mat[(ti, pi)] += 1;
    }
    Ok((classes, mat))
}

/// Binary precision for positive class `pos_label` (default `1`).
pub fn precision_binary(
    y_true: &Array1<usize>,
    y_pred: &Array1<usize>,
    pos_label: usize,
) -> Result<f64> {
    check_len(y_true.len(), y_pred.len())?;
    let (tp, fp, _) = binary_counts(y_true, y_pred, pos_label);
    Ok(if tp + fp == 0 {
        0.0
    } else {
        tp as f64 / (tp + fp) as f64
    })
}

/// Binary recall for positive class `pos_label` (default `1`).
pub fn recall_binary(
    y_true: &Array1<usize>,
    y_pred: &Array1<usize>,
    pos_label: usize,
) -> Result<f64> {
    check_len(y_true.len(), y_pred.len())?;
    let (tp, _, fn_cnt) = binary_counts(y_true, y_pred, pos_label);
    Ok(if tp + fn_cnt == 0 {
        0.0
    } else {
        tp as f64 / (tp + fn_cnt) as f64
    })
}

/// Binary F1 score for positive class `pos_label` (default `1`).
pub fn f1_binary(y_true: &Array1<usize>, y_pred: &Array1<usize>, pos_label: usize) -> Result<f64> {
    let p = precision_binary(y_true, y_pred, pos_label)?;
    let r = recall_binary(y_true, y_pred, pos_label)?;
    Ok(if p + r <= 1e-15 {
        0.0
    } else {
        2.0 * p * r / (p + r)
    })
}

/// Macro-averaged F1 score across all observed classes.
pub fn f1_macro(y_true: &Array1<usize>, y_pred: &Array1<usize>) -> Result<f64> {
    let (classes, _) = confusion_matrix(y_true, y_pred)?;
    let sum: f64 = classes
        .iter()
        .map(|&c| f1_binary(y_true, y_pred, c).unwrap_or(0.0))
        .sum();
    Ok(sum / classes.len() as f64)
}

/// Support-weighted F1 score across all observed classes.
pub fn f1_weighted(y_true: &Array1<usize>, y_pred: &Array1<usize>) -> Result<f64> {
    let (classes, _) = confusion_matrix(y_true, y_pred)?;
    let total = y_true.len() as f64;
    let mut acc = 0.0;
    for cls in classes {
        let support = y_true.iter().filter(|&&v| v == cls).count() as f64;
        acc += (support / total) * f1_binary(y_true, y_pred, cls)?;
    }
    Ok(acc)
}

/// Binary ROC-AUC score computed via exact rank-sum / Mann-Whitney U with mid-rank tie handling.
///
/// `y_true` should contain binary labels (`0` / `1`), and `y_score` holds predicted probabilities
/// or decision scores for class `1`.
pub fn roc_auc_score(y_true: &Array1<usize>, y_score: &Array1<f64>) -> Result<f64> {
    check_len(y_true.len(), y_score.len())?;
    let n = y_true.len();
    let n_pos = y_true.iter().filter(|&&v| v == 1).count();
    let n_neg = n - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return Err(MlError::InvalidData(
            "ROC-AUC requires at least one positive (1) and one negative (0) label".to_owned(),
        ));
    }

    let mut pairs: Vec<(f64, usize)> = y_score
        .iter()
        .copied()
        .zip(y_true.iter().copied())
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Assign 1-based average ranks for ties
    let mut rank_sum_pos = 0.0;
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (pairs[j].0 - pairs[i].0).abs() <= 1e-15 {
            j += 1;
        }
        let avg_rank = ((i + 1) + j) as f64 / 2.0;
        for &(_, label) in &pairs[i..j] {
            if label == 1 {
                rank_sum_pos += avg_rank;
            }
        }
        i = j;
    }

    let u = rank_sum_pos - (n_pos * (n_pos + 1)) as f64 / 2.0;
    Ok(u / (n_pos * n_neg) as f64)
}

/// Binary cross-entropy / log-loss for probabilities of positive class `1`.
pub fn log_loss(y_true: &Array1<usize>, y_prob: &Array1<f64>) -> Result<f64> {
    check_len(y_true.len(), y_prob.len())?;
    let eps = 1e-15;
    let sum: f64 = y_true
        .iter()
        .zip(y_prob.iter())
        .map(|(&y, &p)| {
            let p_c = p.clamp(eps, 1.0 - eps);
            if y == 1 { -p_c.ln() } else { -(1.0 - p_c).ln() }
        })
        .sum();
    Ok(sum / y_true.len() as f64)
}

/// Classification scorer enum (higher is always better).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ClassificationMetric {
    /// Classification accuracy.
    Accuracy,
    /// Binary F1 score (positive class `1`).
    F1Binary,
    /// Macro-averaged F1 score.
    F1Macro,
    /// Support-weighted F1 score.
    F1Weighted,
}

impl ClassificationMetric {
    /// Compute higher-is-better classification score.
    pub fn score(self, y_true: &Array1<usize>, y_pred: &Array1<usize>) -> Result<f64> {
        match self {
            Self::Accuracy => accuracy(y_true, y_pred),
            Self::F1Binary => f1_binary(y_true, y_pred, 1),
            Self::F1Macro => f1_macro(y_true, y_pred),
            Self::F1Weighted => f1_weighted(y_true, y_pred),
        }
    }
}

fn binary_counts(
    y_true: &Array1<usize>,
    y_pred: &Array1<usize>,
    pos: usize,
) -> (usize, usize, usize) {
    let mut tp = 0;
    let mut fp = 0;
    let mut fn_cnt = 0;
    for (&t, &p) in y_true.iter().zip(y_pred.iter()) {
        match (t == pos, p == pos) {
            (true, true) => tp += 1,
            (false, true) => fp += 1,
            (true, false) => fn_cnt += 1,
            (false, false) => {}
        }
    }
    (tp, fp, fn_cnt)
}

fn check_len(a: usize, b: usize) -> Result<()> {
    if a == 0 {
        return Err(MlError::EmptyInput(
            "metric input arrays cannot be empty".to_owned(),
        ));
    }
    if a != b {
        return Err(MlError::ShapeMismatch(format!(
            "y_true has length {a} but y_pred has length {b}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn regression_metrics_exact() {
        let y_true = array![3.0, -0.5, 2.0, 7.0];
        let y_pred = array![2.5, 0.0, 2.0, 8.0];
        assert!((mse(&y_true, &y_pred).unwrap() - 0.375).abs() < 1e-12);
        assert!((mae(&y_true, &y_pred).unwrap() - 0.5).abs() < 1e-12);
        assert!((r2_score(&y_true, &y_pred).unwrap() - 0.948_608_137_044_967_9).abs() < 1e-12);
    }

    #[test]
    fn roc_auc_matches_sklearn_with_ties() {
        let y_true = array![0usize, 0, 1, 1];
        let y_score = array![0.1, 0.4, 0.35, 0.8];
        assert!((roc_auc_score(&y_true, &y_score).unwrap() - 0.75).abs() < 1e-12);

        let y_tied = array![0.5, 0.5, 0.5, 0.5];
        assert!((roc_auc_score(&y_true, &y_tied).unwrap() - 0.5).abs() < 1e-12);
    }
}
