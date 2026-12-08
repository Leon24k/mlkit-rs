//! Core machine learning traits following a compile-time typestate design.
//!
//! Unfitted configurations implement [`Fit`] by borrowing `&self`, which allows
//! the same configuration to be fitted repeatedly in parallel across CV folds.
//! Calling [`Fit::fit`] yields a distinct fitted model type implementing
//! [`Transform`], [`Predict`], [`PredictProba`], or [`PredictOne`].

use ndarray::{Array1, Array2};

use crate::error::Result;

/// Trains a model or stateful transformer from input features `X` and optional targets `Y`.
///
/// Notice that `fit` takes `&self` rather than consuming `self`, making every estimator
/// natively reusable across k-fold cross-validation and hyperparameter search.
pub trait Fit<X: ?Sized, Y: ?Sized = ()> {
    /// The concrete fitted type produced after training.
    type Fitted;

    /// Fit parameters on `(x, y)` and return the trained model or transformer.
    fn fit(&self, x: &X, y: &Y) -> Result<Self::Fitted>;
}

/// Applies a fitted transformation to a batch of inputs.
pub trait Transform<X: ?Sized> {
    /// Output representation produced by the transformation.
    type Output;

    /// Transform `x` using parameters learned during `fit`.
    fn transform(&self, x: &X) -> Result<Self::Output>;
}

/// Applies a fitted transformation to a single input record (low-latency online path).
pub trait TransformOne<R: ?Sized> {
    /// Output representation for a single transformed record.
    type Output;

    /// Transform a single record `row`.
    fn transform_one(&self, row: &R) -> Result<Self::Output>;
}

/// Return pair produced by [`FitTransform::fit_transform`].
pub type FitTransformOutput<T, X, Y> = (
    <T as Fit<X, Y>>::Fitted,
    <<T as Fit<X, Y>>::Fitted as Transform<X>>::Output,
);

/// Convenience trait combining [`Fit`] and [`Transform`] in one call.
pub trait FitTransform<X: ?Sized, Y: ?Sized = ()>: Fit<X, Y>
where
    Self::Fitted: Transform<X>,
{
    /// Fit on `(x, y)` and immediately transform `x`, returning both the fitted
    /// transformer and the transformed output.
    fn fit_transform(&self, x: &X, y: &Y) -> Result<FitTransformOutput<Self, X, Y>> {
        let fitted = self.fit(x, y)?;
        let transformed = fitted.transform(x)?;
        Ok((fitted, transformed))
    }
}

impl<T, X, Y> FitTransform<X, Y> for T
where
    X: ?Sized,
    Y: ?Sized,
    T: Fit<X, Y>,
    T::Fitted: Transform<X>,
{
}

/// Generates batch predictions from a fitted estimator.
pub trait Predict<X: ?Sized> {
    /// Prediction output type (e.g., `Array1<f64>` or `Array1<usize>`).
    type Output;

    /// Predict targets for all samples in `x`.
    fn predict(&self, x: &X) -> Result<Self::Output>;
}

/// Generates class probability estimates for a batch of samples.
pub trait PredictProba<X: ?Sized> {
    /// Predict class probabilities as an `(n_samples, n_classes)` matrix.
    fn predict_proba(&self, x: &X) -> Result<Array2<f64>>;
}

/// Generates a prediction for a single record without allocating a batch matrix.
pub trait PredictOne<R: ?Sized> {
    /// Single-sample prediction type (e.g., `f64` or `usize`).
    type Output;

    /// Predict target for a single input record.
    fn predict_one(&self, row: &R) -> Result<Self::Output>;
}

/// Fitted estimators exposing one importance score per input feature.
///
/// Used by recursive feature elimination (`RFE`, `RFECV`): features with the lowest
/// scores are pruned first. Tree ensembles report impurity / gain importances;
/// linear models report absolute coefficients.
pub trait FeatureImportances {
    /// Non-negative importance per input feature (higher means more important).
    fn importance_scores(&self) -> Vec<f64>;
}

/// Abstracts any row-indexable feature container (`Array2<f64>`, [`crate::Table`], etc.)
/// so cross-validation splitters and hyperparameter search work seamlessly on both
/// dense matrices and mixed-type tabular data without data leakage.
pub trait SampleSet: Sized {
    /// Number of rows (samples) in the dataset.
    fn n_samples(&self) -> usize;

    /// Extract a subset of rows by index, preserving order.
    fn select_rows(&self, indices: &[usize]) -> Result<Self>;
}

impl SampleSet for Array2<f64> {
    fn n_samples(&self) -> usize {
        self.nrows()
    }

    fn select_rows(&self, indices: &[usize]) -> Result<Self> {
        let n_cols = self.ncols();
        let n_rows = self.nrows();
        let mut data = Vec::with_capacity(indices.len() * n_cols);
        for &idx in indices {
            if idx >= n_rows {
                return Err(crate::MlError::ShapeMismatch(format!(
                    "row index {idx} out of bounds for matrix with {n_rows} rows"
                )));
            }
            let row = self.row(idx);
            data.extend(row.iter().copied());
        }
        Array2::from_shape_vec((indices.len(), n_cols), data)
            .map_err(|e| crate::MlError::ShapeMismatch(e.to_string()))
    }
}

/// Abstracts row-indexable target vectors (`Array1<f64>`, `Array1<usize>`, `Vec<T>`).
pub trait TargetSet: Sized {
    /// Number of target entries.
    fn len(&self) -> usize;

    /// Returns `true` if there are zero target entries.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Extract target entries at the given row indices.
    fn select_indices(&self, indices: &[usize]) -> Result<Self>;
}

impl<T: Clone> TargetSet for Array1<T> {
    fn len(&self) -> usize {
        self.len()
    }

    fn select_indices(&self, indices: &[usize]) -> Result<Self> {
        let n = self.len();
        let mut out = Vec::with_capacity(indices.len());
        for &idx in indices {
            if idx >= n {
                return Err(crate::MlError::ShapeMismatch(format!(
                    "target index {idx} out of bounds for length {n}"
                )));
            }
            out.push(self[idx].clone());
        }
        Ok(Array1::from_vec(out))
    }
}

impl<T: Clone> TargetSet for Vec<T> {
    fn len(&self) -> usize {
        self.len()
    }

    fn select_indices(&self, indices: &[usize]) -> Result<Self> {
        let n = self.len();
        let mut out = Vec::with_capacity(indices.len());
        for &idx in indices {
            if idx >= n {
                return Err(crate::MlError::ShapeMismatch(format!(
                    "target index {idx} out of bounds for length {n}"
                )));
            }
            out.push(self[idx].clone());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn row_selection_preserves_order_and_rejects_out_of_bounds() {
        let x = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        assert_eq!(x.n_samples(), 3);
        assert_eq!(
            x.select_rows(&[2, 0]).unwrap(),
            array![[5.0, 6.0], [1.0, 2.0]]
        );
        assert!(x.select_rows(&[3]).is_err());

        let y = array![10usize, 20, 30];
        assert_eq!(TargetSet::len(&y), 3);
        assert!(!TargetSet::is_empty(&y));
        assert_eq!(y.select_indices(&[2, 2]).unwrap(), array![30, 30]);
        assert!(y.select_indices(&[3]).is_err());

        let v = vec!["a", "b"];
        assert_eq!(v.select_indices(&[1, 0]).unwrap(), vec!["b", "a"]);
        assert!(v.select_indices(&[2]).is_err());
        assert!(TargetSet::is_empty(&Vec::<u8>::new()));
    }

    struct Doubler;
    impl Fit<[f64]> for Doubler {
        type Fitted = Self;
        fn fit(&self, _x: &[f64], _y: &()) -> Result<Self> {
            Ok(Self)
        }
    }
    impl Transform<[f64]> for Doubler {
        type Output = Vec<f64>;
        fn transform(&self, x: &[f64]) -> Result<Vec<f64>> {
            Ok(x.iter().map(|v| v * 2.0).collect())
        }
    }

    #[test]
    fn fit_transform_fits_then_transforms() {
        let (_, out) = Doubler.fit_transform(&[1.0, 2.0][..], &()).unwrap();
        assert_eq!(out, vec![2.0, 4.0]);
    }
}
