//! Numeric feature scalers: [`StandardScaler`], [`MinMaxScaler`], and [`RobustScaler`].

use mlkit_core::{Fit, MlError, Result, Transform, TransformOne};
use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Standardizes numeric features by removing the mean and scaling to unit variance.
///
/// Matches `scikit-learn`'s `StandardScaler` semantics: constant columns (zero variance)
/// receive a scale of `1.0` so transformation does not produce `NaN`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandardScaler {
    with_mean: bool,
    with_std: bool,
}

impl Default for StandardScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl StandardScaler {
    /// Create a `StandardScaler` with `with_mean = true` and `with_std = true`.
    pub fn new() -> Self {
        Self {
            with_mean: true,
            with_std: true,
        }
    }

    /// Enable or disable centering data by subtracting the feature mean.
    pub fn with_mean(mut self, with_mean: bool) -> Self {
        self.with_mean = with_mean;
        self
    }

    /// Enable or disable scaling data by dividing by the feature standard deviation.
    pub fn with_std(mut self, with_std: bool) -> Self {
        self.with_std = with_std;
        self
    }
}

/// Fitted state of [`StandardScaler`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedStandardScaler {
    n_features: usize,
    mean: Vec<f64>,
    scale: Vec<f64>,
    with_mean: bool,
    with_std: bool,
}

impl FittedStandardScaler {
    /// Per-feature mean learned during fitting.
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Per-feature scale (standard deviation, or `1.0` for constant features).
    pub fn scale(&self) -> &[f64] {
        &self.scale
    }

    /// Number of features seen during `fit`.
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Invert the scaling transformation back to original feature units.
    pub fn inverse_transform(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        validate_ncols(x.ncols(), self.n_features, "StandardScaler")?;
        let mut out = x.clone();
        for mut row in out.rows_mut() {
            for c in 0..self.n_features {
                let mut v = row[c];
                if self.with_std {
                    v *= self.scale[c];
                }
                if self.with_mean {
                    v += self.mean[c];
                }
                row[c] = v;
            }
        }
        Ok(out)
    }
}

impl Fit<Array2<f64>> for StandardScaler {
    type Fitted = FittedStandardScaler;

    fn fit(&self, x: &Array2<f64>, _y: &()) -> Result<Self::Fitted> {
        let (n_rows, n_cols) = x.dim();
        if n_rows == 0 || n_cols == 0 {
            return Err(MlError::EmptyInput(
                "StandardScaler requires non-empty input matrix".to_owned(),
            ));
        }

        let mut mean = vec![0.0; n_cols];
        let mut scale = vec![1.0; n_cols];

        for c in 0..n_cols {
            let mut count = 0usize;
            let mut sum = 0.0;
            for r in 0..n_rows {
                let v = x[(r, c)];
                if v.is_finite() {
                    sum += v;
                    count += 1;
                } else if v.is_infinite() {
                    return Err(MlError::InvalidData(format!(
                        "infinite value in column {c} at row {r}"
                    )));
                }
            }
            if count == 0 {
                return Err(MlError::InvalidData(format!(
                    "column {c} contains only NaN values"
                )));
            }
            let mu = sum / count as f64;
            mean[c] = mu;

            if self.with_std {
                let mut var_sum = 0.0;
                for r in 0..n_rows {
                    let v = x[(r, c)];
                    if v.is_finite() {
                        let d = v - mu;
                        var_sum += d * d;
                    }
                }
                let std = (var_sum / count as f64).sqrt();
                scale[c] = if std > 1e-12 { std } else { 1.0 };
            }
        }

        Ok(FittedStandardScaler {
            n_features: n_cols,
            mean,
            scale,
            with_mean: self.with_mean,
            with_std: self.with_std,
        })
    }
}

impl Transform<Array2<f64>> for FittedStandardScaler {
    type Output = Array2<f64>;

    fn transform(&self, x: &Array2<f64>) -> Result<Self::Output> {
        validate_ncols(x.ncols(), self.n_features, "StandardScaler")?;
        let mut out = x.clone();
        for mut row in out.rows_mut() {
            for c in 0..self.n_features {
                let mut v = row[c];
                if self.with_mean {
                    v -= self.mean[c];
                }
                if self.with_std {
                    v /= self.scale[c];
                }
                row[c] = v;
            }
        }
        Ok(out)
    }
}

impl TransformOne<[f64]> for FittedStandardScaler {
    type Output = Vec<f64>;

    fn transform_one(&self, row: &[f64]) -> Result<Self::Output> {
        validate_ncols(row.len(), self.n_features, "StandardScaler")?;
        let mut out = Vec::with_capacity(self.n_features);
        for (c, &val) in row.iter().enumerate() {
            let mut v = val;
            if self.with_mean {
                v -= self.mean[c];
            }
            if self.with_std {
                v /= self.scale[c];
            }
            out.push(v);
        }
        Ok(out)
    }
}

/// Scales each numeric feature linearly into a target range `[min, max]` (default `[0.0, 1.0]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinMaxScaler {
    feature_range: (f64, f64),
    clip: bool,
}

impl Default for MinMaxScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl MinMaxScaler {
    /// Create a `MinMaxScaler` targeting `[0.0, 1.0]`.
    pub fn new() -> Self {
        Self {
            feature_range: (0.0, 1.0),
            clip: false,
        }
    }

    /// Set the desired `(min, max)` output range.
    pub fn feature_range(mut self, min: f64, max: f64) -> Self {
        self.feature_range = (min, max);
        self
    }

    /// Clip transformed values to stay within `feature_range` on unseen out-of-range inputs.
    pub fn clip(mut self, clip: bool) -> Self {
        self.clip = clip;
        self
    }
}

/// Fitted state of [`MinMaxScaler`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedMinMaxScaler {
    n_features: usize,
    data_min: Vec<f64>,
    data_range: Vec<f64>,
    feature_range: (f64, f64),
    clip: bool,
}

impl FittedMinMaxScaler {
    /// Minimum observed value per feature during fitting.
    pub fn data_min(&self) -> &[f64] {
        &self.data_min
    }

    /// Observed range (`max - min`, or `1.0` if constant) per feature.
    pub fn data_range(&self) -> &[f64] {
        &self.data_range
    }

    /// Invert the min-max scaling back to original feature units.
    pub fn inverse_transform(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        validate_ncols(x.ncols(), self.n_features, "MinMaxScaler")?;
        let (rmin, rmax) = self.feature_range;
        let span = rmax - rmin;
        let mut out = x.clone();
        for mut row in out.rows_mut() {
            for c in 0..self.n_features {
                row[c] = ((row[c] - rmin) / span) * self.data_range[c] + self.data_min[c];
            }
        }
        Ok(out)
    }

    #[inline]
    fn scale_value(&self, c: usize, value: f64) -> f64 {
        let (rmin, rmax) = self.feature_range;
        let std_val = (value - self.data_min[c]) / self.data_range[c];
        let scaled = std_val * (rmax - rmin) + rmin;
        if self.clip {
            scaled.clamp(rmin, rmax)
        } else {
            scaled
        }
    }
}

impl Fit<Array2<f64>> for MinMaxScaler {
    type Fitted = FittedMinMaxScaler;

    fn fit(&self, x: &Array2<f64>, _y: &()) -> Result<Self::Fitted> {
        let (rmin, rmax) = self.feature_range;
        if !(rmin.is_finite() && rmax.is_finite() && rmin < rmax) {
            return Err(MlError::invalid_param(
                "feature_range",
                "minimum must be finite and strictly less than maximum",
            ));
        }
        let (n_rows, n_cols) = x.dim();
        if n_rows == 0 || n_cols == 0 {
            return Err(MlError::EmptyInput(
                "MinMaxScaler requires non-empty input matrix".to_owned(),
            ));
        }

        let mut data_min = vec![0.0; n_cols];
        let mut data_range = vec![1.0; n_cols];

        for c in 0..n_cols {
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for r in 0..n_rows {
                let v = x[(r, c)];
                if v.is_finite() {
                    if v < min_v {
                        min_v = v;
                    }
                    if v > max_v {
                        max_v = v;
                    }
                } else if v.is_infinite() {
                    return Err(MlError::InvalidData(format!(
                        "infinite value in column {c} at row {r}"
                    )));
                }
            }
            if !min_v.is_finite() {
                return Err(MlError::InvalidData(format!(
                    "column {c} contains only NaN values"
                )));
            }
            data_min[c] = min_v;
            let range = max_v - min_v;
            data_range[c] = if range > 1e-12 { range } else { 1.0 };
        }

        Ok(FittedMinMaxScaler {
            n_features: n_cols,
            data_min,
            data_range,
            feature_range: self.feature_range,
            clip: self.clip,
        })
    }
}

impl Transform<Array2<f64>> for FittedMinMaxScaler {
    type Output = Array2<f64>;

    fn transform(&self, x: &Array2<f64>) -> Result<Self::Output> {
        validate_ncols(x.ncols(), self.n_features, "MinMaxScaler")?;
        let mut out = x.clone();
        for mut row in out.rows_mut() {
            for c in 0..self.n_features {
                row[c] = self.scale_value(c, row[c]);
            }
        }
        Ok(out)
    }
}

impl TransformOne<[f64]> for FittedMinMaxScaler {
    type Output = Vec<f64>;

    fn transform_one(&self, row: &[f64]) -> Result<Self::Output> {
        validate_ncols(row.len(), self.n_features, "MinMaxScaler")?;
        Ok((0..self.n_features)
            .map(|c| self.scale_value(c, row[c]))
            .collect())
    }
}

/// Scales features using statistics robust to outliers (median and interquartile range).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RobustScaler {
    with_centering: bool,
    with_scaling: bool,
    quantile_range: (f64, f64),
}

impl Default for RobustScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl RobustScaler {
    /// Create a `RobustScaler` centering by the median and scaling by the IQR (`0.25..0.75`).
    pub fn new() -> Self {
        Self {
            with_centering: true,
            with_scaling: true,
            quantile_range: (0.25, 0.75),
        }
    }

    /// Enable or disable centering by the median.
    pub fn with_centering(mut self, with_centering: bool) -> Self {
        self.with_centering = with_centering;
        self
    }

    /// Enable or disable scaling by the quantile range.
    pub fn with_scaling(mut self, with_scaling: bool) -> Self {
        self.with_scaling = with_scaling;
        self
    }

    /// Set custom quantile bounds `(q_low, q_high)` in `(0.0, 1.0)`.
    pub fn quantile_range(mut self, q_low: f64, q_high: f64) -> Self {
        self.quantile_range = (q_low, q_high);
        self
    }
}

/// Fitted state of [`RobustScaler`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedRobustScaler {
    n_features: usize,
    center: Vec<f64>,
    scale: Vec<f64>,
    with_centering: bool,
    with_scaling: bool,
}

impl FittedRobustScaler {
    /// Per-feature median learned during fitting.
    pub fn center(&self) -> &[f64] {
        &self.center
    }

    /// Per-feature interquartile scale learned during fitting.
    pub fn scale(&self) -> &[f64] {
        &self.scale
    }
}

impl Fit<Array2<f64>> for RobustScaler {
    type Fitted = FittedRobustScaler;

    fn fit(&self, x: &Array2<f64>, _y: &()) -> Result<Self::Fitted> {
        let (ql, qh) = self.quantile_range;
        if !(0.0..1.0).contains(&ql) || !(0.0..=1.0).contains(&qh) || ql >= qh {
            return Err(MlError::invalid_param(
                "quantile_range",
                "quantiles must satisfy 0.0 <= q_low < q_high <= 1.0",
            ));
        }
        let (n_rows, n_cols) = x.dim();
        if n_rows == 0 || n_cols == 0 {
            return Err(MlError::EmptyInput(
                "RobustScaler requires non-empty input matrix".to_owned(),
            ));
        }

        let mut center = vec![0.0; n_cols];
        let mut scale = vec![1.0; n_cols];

        for c in 0..n_cols {
            let mut vals: Vec<f64> = x
                .column(c)
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            if vals.is_empty() {
                return Err(MlError::InvalidData(format!(
                    "column {c} contains no finite values"
                )));
            }
            vals.sort_by(f64::total_cmp);
            center[c] = percentile_sorted(&vals, 0.5);
            let iqr = percentile_sorted(&vals, qh) - percentile_sorted(&vals, ql);
            scale[c] = if iqr > 1e-12 { iqr } else { 1.0 };
        }

        Ok(FittedRobustScaler {
            n_features: n_cols,
            center,
            scale,
            with_centering: self.with_centering,
            with_scaling: self.with_scaling,
        })
    }
}

impl Transform<Array2<f64>> for FittedRobustScaler {
    type Output = Array2<f64>;

    fn transform(&self, x: &Array2<f64>) -> Result<Self::Output> {
        validate_ncols(x.ncols(), self.n_features, "RobustScaler")?;
        let mut out = x.clone();
        for mut row in out.rows_mut() {
            for c in 0..self.n_features {
                let mut v = row[c];
                if self.with_centering {
                    v -= self.center[c];
                }
                if self.with_scaling {
                    v /= self.scale[c];
                }
                row[c] = v;
            }
        }
        Ok(out)
    }
}

impl TransformOne<[f64]> for FittedRobustScaler {
    type Output = Vec<f64>;

    fn transform_one(&self, row: &[f64]) -> Result<Self::Output> {
        validate_ncols(row.len(), self.n_features, "RobustScaler")?;
        Ok((0..self.n_features)
            .map(|c| {
                let mut v = row[c];
                if self.with_centering {
                    v -= self.center[c];
                }
                if self.with_scaling {
                    v /= self.scale[c];
                }
                v
            })
            .collect())
    }
}

pub(crate) fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub(crate) fn validate_ncols(actual: usize, expected: usize, name: &str) -> Result<()> {
    if actual != expected {
        return Err(MlError::ShapeMismatch(format!(
            "{name} expected {expected} features, got {actual}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlkit_core::FitTransform;
    use ndarray::array;

    #[test]
    fn standard_scaler_matches_sklearn_and_roundtrips() {
        let x = array![[0.0, 5.0], [2.0, 5.0], [4.0, 5.0]];
        let (fitted, scaled) = StandardScaler::new().fit_transform(&x, &()).unwrap();
        assert!((fitted.mean()[0] - 2.0).abs() < 1e-12);
        assert!((fitted.scale()[1] - 1.0).abs() < 1e-12); // constant column safe
        assert!((scaled[(0, 0)] + 1.224_744_871_391_589).abs() < 1e-9);
        assert!((scaled[(1, 0)]).abs() < 1e-12);
        assert!((scaled[(2, 1)]).abs() < 1e-12);

        let one = fitted.transform_one(&[4.0, 5.0]).unwrap();
        assert!((one[0] - scaled[(2, 0)]).abs() < 1e-12);

        let inv = fitted.inverse_transform(&scaled).unwrap();
        for (a, b) in inv.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn minmax_scaler_clips_out_of_range() {
        let x = array![[10.0], [20.0], [30.0]];
        let fitted = MinMaxScaler::new().clip(true).fit(&x, &()).unwrap();
        let test = array![[0.0], [25.0], [50.0]];
        let out = fitted.transform(&test).unwrap();
        assert!((out[(0, 0)] - 0.0).abs() < 1e-12);
        assert!((out[(1, 0)] - 0.75).abs() < 1e-12);
        assert!((out[(2, 0)] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn robust_scaler_ignores_outliers() {
        let x = array![[1.0], [2.0], [3.0], [4.0], [1000.0]];
        let (fitted, scaled) = RobustScaler::new().fit_transform(&x, &()).unwrap();
        assert!((fitted.center()[0] - 3.0).abs() < 1e-12);
        assert!((fitted.scale()[0] - 2.0).abs() < 1e-12);
        assert!((scaled[(2, 0)]).abs() < 1e-12);
    }
}
