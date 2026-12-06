//! Adapter for the [`perpetual`](https://crates.io/crates/perpetual) self-generalizing
//! gradient boosting machine (hyperparameter-free: tune a single `budget`).
//!
//! [`PerpetualRegressor`] (squared loss) and [`PerpetualClassifier`] (binary log-loss)
//! implement `mlkit` [`Fit`] / [`Predict`] / [`PredictProba`] / [`PredictOne`], so they
//! run inside `Pipeline`, `cross_val_score`, and `GridSearchCV`.

use mlkit_core::{Fit, MlError, Predict, PredictOne, PredictProba, Result};
use ndarray::{Array1, Array2};
use perpetual::objective::Objective;
use perpetual::{Matrix, PerpetualBooster};
use serde::{Deserialize, Serialize};

fn column_major(x: &Array2<f64>) -> Vec<f64> {
    x.t().iter().copied().collect()
}

fn check_features(expected: usize, got: usize) -> Result<()> {
    if expected == got {
        Ok(())
    } else {
        Err(MlError::ShapeMismatch(format!(
            "Perpetual model expected {expected} features, got {got}"
        )))
    }
}

fn fit_booster(config: &PerpetualBooster, x: &Array2<f64>, y: &[f64]) -> Result<PerpetualBooster> {
    if x.nrows() == 0 || x.ncols() == 0 {
        return Err(MlError::EmptyInput(
            "Perpetual requires a non-empty X".to_owned(),
        ));
    }
    if x.nrows() != y.len() {
        return Err(MlError::ShapeMismatch(format!(
            "X has {} rows but y has {}",
            x.nrows(),
            y.len()
        )));
    }
    let data = column_major(x);
    let mut booster = config.clone();
    booster
        .fit(&Matrix::new(&data, x.nrows(), x.ncols()), y, None, None)
        .map_err(|e| MlError::External(e.to_string()))?;
    Ok(booster)
}

fn raw_predict(booster: &PerpetualBooster, x: &Array2<f64>) -> Vec<f64> {
    let data = column_major(x);
    booster.predict(&Matrix::new(&data, x.nrows(), x.ncols()), true)
}

fn raw_predict_one(booster: &PerpetualBooster, row: &[f64]) -> f64 {
    booster.predict(&Matrix::new(row, 1, row.len()), false)[0]
}

/// Perpetual gradient boosting regressor (squared loss).
#[derive(Clone)]
pub struct PerpetualRegressor {
    booster: PerpetualBooster,
}

impl Default for PerpetualRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl PerpetualRegressor {
    /// Squared-loss booster with Perpetual's default `budget = 0.5`.
    pub fn new() -> Self {
        Self::with_booster(PerpetualBooster::default().set_objective(Objective::SquaredLoss))
    }

    /// Wrap a fully configured [`PerpetualBooster`] (any regression objective).
    pub fn with_booster(booster: PerpetualBooster) -> Self {
        Self { booster }
    }

    /// Fitting budget: larger means more predictive power and longer training.
    pub fn budget(self, budget: f32) -> Self {
        Self::with_booster(self.booster.set_budget(budget))
    }
}

/// Fitted [`PerpetualRegressor`].
#[derive(Clone, Serialize, Deserialize)]
pub struct FittedPerpetualRegressor {
    booster: PerpetualBooster,
    n_features: usize,
}

impl FittedPerpetualRegressor {
    /// Borrow the underlying fitted booster (feature importance, SHAP, export, ...).
    pub fn booster(&self) -> &PerpetualBooster {
        &self.booster
    }
}

impl Fit<Array2<f64>, Array1<f64>> for PerpetualRegressor {
    type Fitted = FittedPerpetualRegressor;

    fn fit(&self, x: &Array2<f64>, y: &Array1<f64>) -> Result<Self::Fitted> {
        Ok(FittedPerpetualRegressor {
            booster: fit_booster(&self.booster, x, &y.to_vec())?,
            n_features: x.ncols(),
        })
    }
}

impl Predict<Array2<f64>> for FittedPerpetualRegressor {
    type Output = Array1<f64>;

    fn predict(&self, x: &Array2<f64>) -> Result<Self::Output> {
        check_features(self.n_features, x.ncols())?;
        Ok(Array1::from_vec(raw_predict(&self.booster, x)))
    }
}

impl PredictOne<[f64]> for FittedPerpetualRegressor {
    type Output = f64;

    fn predict_one(&self, row: &[f64]) -> Result<f64> {
        check_features(self.n_features, row.len())?;
        Ok(raw_predict_one(&self.booster, row))
    }
}

/// Perpetual binary classifier (log-loss). Labels must be `0` or `1`.
#[derive(Clone)]
pub struct PerpetualClassifier {
    booster: PerpetualBooster,
}

impl Default for PerpetualClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl PerpetualClassifier {
    /// Log-loss booster with Perpetual's default `budget = 0.5`.
    pub fn new() -> Self {
        Self {
            booster: PerpetualBooster::default().set_objective(Objective::LogLoss),
        }
    }

    /// Fitting budget: larger means more predictive power and longer training.
    pub fn budget(mut self, budget: f32) -> Self {
        self.booster = self.booster.set_budget(budget);
        self
    }
}

/// Fitted [`PerpetualClassifier`].
#[derive(Clone, Serialize, Deserialize)]
pub struct FittedPerpetualClassifier {
    booster: PerpetualBooster,
    n_features: usize,
}

impl FittedPerpetualClassifier {
    /// Borrow the underlying fitted booster.
    pub fn booster(&self) -> &PerpetualBooster {
        &self.booster
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

impl Fit<Array2<f64>, Array1<usize>> for PerpetualClassifier {
    type Fitted = FittedPerpetualClassifier;

    fn fit(&self, x: &Array2<f64>, y: &Array1<usize>) -> Result<Self::Fitted> {
        if let Some(&bad) = y.iter().find(|&&v| v > 1) {
            return Err(MlError::InvalidData(format!(
                "PerpetualClassifier supports binary labels 0/1 only, found {bad}"
            )));
        }
        let yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();
        Ok(FittedPerpetualClassifier {
            booster: fit_booster(&self.booster, x, &yf)?,
            n_features: x.ncols(),
        })
    }
}

impl Predict<Array2<f64>> for FittedPerpetualClassifier {
    type Output = Array1<usize>;

    fn predict(&self, x: &Array2<f64>) -> Result<Self::Output> {
        check_features(self.n_features, x.ncols())?;
        Ok(raw_predict(&self.booster, x)
            .into_iter()
            .map(|z| usize::from(z > 0.0))
            .collect())
    }
}

impl PredictProba<Array2<f64>> for FittedPerpetualClassifier {
    fn predict_proba(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        check_features(self.n_features, x.ncols())?;
        let raw = raw_predict(&self.booster, x);
        let mut out = Array2::zeros((raw.len(), 2));
        for (i, z) in raw.into_iter().enumerate() {
            let p = sigmoid(z);
            out[(i, 0)] = 1.0 - p;
            out[(i, 1)] = p;
        }
        Ok(out)
    }
}

impl PredictOne<[f64]> for FittedPerpetualClassifier {
    type Output = usize;

    fn predict_one(&self, row: &[f64]) -> Result<usize> {
        check_features(self.n_features, row.len())?;
        Ok(usize::from(raw_predict_one(&self.booster, row) > 0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> (Array2<f64>, Array1<f64>, Array1<usize>) {
        let n = 200;
        let x = Array2::from_shape_fn((n, 2), |(i, j)| ((i * (j + 3)) % 17) as f64 / 17.0);
        let yr = x.column(0).mapv(|v| 3.0 * v) + x.column(1).mapv(|v| v * v);
        let yc = x.column(0).mapv(|v| usize::from(v > 0.5));
        (x, yr, yc)
    }

    #[test]
    fn regressor_and_classifier_learn() {
        let (x, yr, yc) = data();
        let reg = PerpetualRegressor::new().budget(0.5).fit(&x, &yr).unwrap();
        let pred = reg.predict(&x).unwrap();
        let mse = (&pred - &yr).mapv(|v| v * v).mean().unwrap();
        assert!(mse < 0.1, "mse = {mse}");
        let row = x.row(3).to_vec();
        assert!((reg.predict_one(&row).unwrap() - pred[3]).abs() < 1e-9);

        let clf = PerpetualClassifier::new().fit(&x, &yc).unwrap();
        let acc = clf
            .predict(&x)
            .unwrap()
            .iter()
            .zip(&yc)
            .filter(|(a, b)| a == b)
            .count() as f64
            / yc.len() as f64;
        assert!(acc > 0.95, "acc = {acc}");
        let proba = clf.predict_proba(&x).unwrap();
        assert!((proba.row(0).sum() - 1.0).abs() < 1e-12);
        assert!(
            PerpetualClassifier::new()
                .fit(&x, &yc.mapv(|v| v + 1))
                .is_err()
        );
    }
}
