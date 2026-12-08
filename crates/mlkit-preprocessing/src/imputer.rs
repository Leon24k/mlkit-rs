//! Missing-value imputation for numeric matrices ([`SimpleImputer`]) and
//! categorical columns ([`CategoricalImputer`]).

use std::collections::BTreeMap;

use mlkit_core::{Fit, MlError, Result, Transform, TransformOne};
use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::scaler::{percentile_sorted, validate_ncols};

/// Strategy used by [`SimpleImputer`] to fill missing (`NaN`) numeric entries.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ImputeStrategy {
    /// Replace missing values with the column arithmetic mean.
    Mean,
    /// Replace missing values with the column median.
    Median,
    /// Replace missing values with the most frequent observed value (smallest on ties).
    MostFrequent,
    /// Replace missing values with a fixed constant.
    Constant(f64),
}

/// Univariate imputer for filling missing (`NaN`) numeric values in `Array2<f64>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimpleImputer {
    strategy: ImputeStrategy,
}

impl Default for SimpleImputer {
    fn default() -> Self {
        Self::new(ImputeStrategy::Mean)
    }
}

impl SimpleImputer {
    /// Create a [`SimpleImputer`] with the chosen [`ImputeStrategy`].
    pub fn new(strategy: ImputeStrategy) -> Self {
        Self { strategy }
    }

    /// Shorthand for `SimpleImputer::new(ImputeStrategy::Mean)`.
    pub fn mean() -> Self {
        Self::new(ImputeStrategy::Mean)
    }

    /// Shorthand for `SimpleImputer::new(ImputeStrategy::Median)`.
    pub fn median() -> Self {
        Self::new(ImputeStrategy::Median)
    }

    /// Shorthand for `SimpleImputer::new(ImputeStrategy::Constant(value))`.
    pub fn constant(value: f64) -> Self {
        Self::new(ImputeStrategy::Constant(value))
    }
}

/// Fitted state of [`SimpleImputer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedSimpleImputer {
    n_features: usize,
    statistics: Vec<f64>,
}

impl FittedSimpleImputer {
    /// Fill value learned for each feature column.
    pub fn statistics(&self) -> &[f64] {
        &self.statistics
    }
}

impl Fit<Array2<f64>> for SimpleImputer {
    type Fitted = FittedSimpleImputer;

    fn fit(&self, x: &Array2<f64>, _y: &()) -> Result<Self::Fitted> {
        let (n_rows, n_cols) = x.dim();
        if n_rows == 0 || n_cols == 0 {
            return Err(MlError::EmptyInput(
                "SimpleImputer requires non-empty input matrix".to_owned(),
            ));
        }

        let mut statistics = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            let stat = match self.strategy {
                ImputeStrategy::Constant(v) => {
                    if !v.is_finite() {
                        return Err(MlError::invalid_param(
                            "constant",
                            "fill constant must be finite",
                        ));
                    }
                    v
                }
                ImputeStrategy::Mean => {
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
                            "column {c} has no finite values to compute mean"
                        )));
                    }
                    sum / count as f64
                }
                ImputeStrategy::Median => {
                    let mut vals: Vec<f64> = x
                        .column(c)
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite())
                        .collect();
                    if vals.is_empty() {
                        return Err(MlError::InvalidData(format!(
                            "column {c} has no finite values to compute median"
                        )));
                    }
                    vals.sort_by(f64::total_cmp);
                    percentile_sorted(&vals, 0.5)
                }
                ImputeStrategy::MostFrequent => {
                    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
                    for r in 0..n_rows {
                        let v = x[(r, c)];
                        if v.is_finite() {
                            // Canonicalize -0.0 to +0.0
                            let canon = if v == 0.0 { 0.0_f64 } else { v };
                            *counts.entry(canon.to_bits()).or_insert(0) += 1;
                        }
                    }
                    if counts.is_empty() {
                        return Err(MlError::InvalidData(format!(
                            "column {c} has no finite values to compute mode"
                        )));
                    }
                    counts
                        .into_iter()
                        .max_by(|(bits_a, cnt_a), (bits_b, cnt_b)| {
                            cnt_a.cmp(cnt_b).then_with(|| {
                                f64::from_bits(*bits_b).total_cmp(&f64::from_bits(*bits_a))
                            })
                        })
                        .map_or(0.0, |(bits, _)| f64::from_bits(bits))
                }
            };
            statistics.push(stat);
        }

        Ok(FittedSimpleImputer {
            n_features: n_cols,
            statistics,
        })
    }
}

impl Transform<Array2<f64>> for FittedSimpleImputer {
    type Output = Array2<f64>;

    fn transform(&self, x: &Array2<f64>) -> Result<Self::Output> {
        validate_ncols(x.ncols(), self.n_features, "SimpleImputer")?;
        let mut out = x.clone();
        for mut row in out.rows_mut() {
            for c in 0..self.n_features {
                if row[c].is_nan() {
                    row[c] = self.statistics[c];
                }
            }
        }
        Ok(out)
    }
}

impl TransformOne<[f64]> for FittedSimpleImputer {
    type Output = Vec<f64>;

    fn transform_one(&self, row: &[f64]) -> Result<Self::Output> {
        validate_ncols(row.len(), self.n_features, "SimpleImputer")?;
        Ok((0..self.n_features)
            .map(|c| {
                if row[c].is_nan() {
                    self.statistics[c]
                } else {
                    row[c]
                }
            })
            .collect())
    }
}

/// Strategy used by [`CategoricalImputer`] to fill missing (`None`) string entries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CategoricalImputeStrategy {
    /// Fill missing entries with the most frequent observed category (lexicographically smallest on ties).
    MostFrequent,
    /// Fill missing entries with a constant string label (e.g. `"__missing__"`).
    Constant(String),
}

/// Imputer for a nullable categorical column (`&[Option<String>]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CategoricalImputer {
    strategy: CategoricalImputeStrategy,
}

impl Default for CategoricalImputer {
    fn default() -> Self {
        Self::most_frequent()
    }
}

impl CategoricalImputer {
    /// Impute missing categories using the most frequent observed value.
    pub fn most_frequent() -> Self {
        Self {
            strategy: CategoricalImputeStrategy::MostFrequent,
        }
    }

    /// Impute missing categories with a fixed constant string.
    pub fn constant(value: impl Into<String>) -> Self {
        Self {
            strategy: CategoricalImputeStrategy::Constant(value.into()),
        }
    }

    /// Fit on a single nullable categorical column slice.
    pub fn fit_column(&self, col: &[Option<String>]) -> Result<FittedCategoricalImputer> {
        if col.is_empty() {
            return Err(MlError::EmptyInput(
                "CategoricalImputer requires non-empty column".to_owned(),
            ));
        }
        let fill_value = match &self.strategy {
            CategoricalImputeStrategy::Constant(s) => s.clone(),
            CategoricalImputeStrategy::MostFrequent => {
                let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
                for item in col.iter().flatten() {
                    *counts.entry(item.as_str()).or_insert(0) += 1;
                }
                counts
                    .into_iter()
                    .max_by(|(k1, c1), (k2, c2)| c1.cmp(c2).then_with(|| k2.cmp(k1)))
                    .map(|(k, _)| k.to_owned())
                    .ok_or_else(|| {
                        MlError::InvalidData(
                            "categorical column contains only missing values".to_owned(),
                        )
                    })?
            }
        };
        Ok(FittedCategoricalImputer { fill_value })
    }
}

/// Fitted state of [`CategoricalImputer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FittedCategoricalImputer {
    fill_value: String,
}

impl FittedCategoricalImputer {
    /// Learned fill value.
    pub fn fill_value(&self) -> &str {
        &self.fill_value
    }

    /// Transform a column of nullable strings into non-null strings.
    pub fn transform_column(&self, col: &[Option<String>]) -> Vec<String> {
        col.iter()
            .map(|v| v.clone().unwrap_or_else(|| self.fill_value.clone()))
            .collect()
    }

    /// Transform a single nullable category.
    pub fn transform_value<'a>(&'a self, value: Option<&'a str>) -> &'a str {
        value.unwrap_or(&self.fill_value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlkit_core::FitTransform;
    use ndarray::array;

    #[test]
    fn simple_imputer_fills_nans_with_median() {
        let x = array![[1.0, 10.0], [f64::NAN, 20.0], [9.0, f64::NAN], [3.0, 30.0]];
        let (fitted, out) = SimpleImputer::median().fit_transform(&x, &()).unwrap();
        assert!((fitted.statistics()[0] - 3.0).abs() < 1e-12);
        assert!((fitted.statistics()[1] - 20.0).abs() < 1e-12);
        assert!((out[(1, 0)] - 3.0).abs() < 1e-12);
        assert!((out[(2, 1)] - 20.0).abs() < 1e-12);
    }

    #[test]
    fn categorical_imputer_most_frequent() {
        let col = vec![
            Some("cat".to_owned()),
            None,
            Some("dog".to_owned()),
            Some("cat".to_owned()),
        ];
        let fitted = CategoricalImputer::most_frequent()
            .fit_column(&col)
            .unwrap();
        assert_eq!(fitted.fill_value(), "cat");
        assert_eq!(fitted.transform_value(None), "cat");
        assert_eq!(fitted.transform_value(Some("bird")), "bird");
    }
}
