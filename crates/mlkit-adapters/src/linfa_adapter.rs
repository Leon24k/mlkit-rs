//! Zero-copy adapter bridging any `linfa` estimator into `mlkit-core` traits
//! (`Fit`, `Predict`, `PredictOne`), so Linfa models work natively inside
//! `mlkit::Pipeline`, `ColumnTransformer`, `cross_val_score`, and `GridSearchCV`.

use std::error::Error as StdError;
use std::marker::PhantomData;

use linfa::DatasetBase;
use linfa::traits::{Fit as LinfaFit, Predict as LinfaPredict};
use mlkit_core::{Fit, MlError, Predict, PredictOne, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Ix1};

type AdapterMarker<T, M, E> = PhantomData<fn() -> (T, M, E)>;

/// Wraps any `linfa` unfitted parameter struct `P` (e.g., `linfa_trees::DecisionTree::params()`,
/// `linfa_svm::Svm::params()`, `linfa_linear::LinearRegression::default()`) so it implements
/// [`mlkit_core::Fit<Array2<f64>, Array1<T>>`].
#[derive(Debug)]
pub struct LinfaEstimator<P, T, M, E> {
    params: P,
    _marker: AdapterMarker<T, M, E>,
}

impl<P: Clone, T, M, E> Clone for LinfaEstimator<P, T, M, E> {
    fn clone(&self) -> Self {
        Self {
            params: self.params.clone(),
            _marker: PhantomData,
        }
    }
}

impl<P, T, M, E> LinfaEstimator<P, T, M, E> {
    /// Wrap a `linfa` parameter builder into an `mlkit-rs`-compatible estimator.
    pub fn new(params: P) -> Self {
        Self {
            params,
            _marker: PhantomData,
        }
    }

    /// Borrow the underlying `linfa` parameter configuration.
    pub fn inner(&self) -> &P {
        &self.params
    }
}

/// Wraps a fitted `linfa` model so it implements [`mlkit_core::Predict`] and [`mlkit_core::PredictOne`].
#[derive(Debug)]
pub struct FittedLinfaEstimator<M, T> {
    model: M,
    _target: PhantomData<fn() -> T>,
}

impl<M: Clone, T> Clone for FittedLinfaEstimator<M, T> {
    fn clone(&self) -> Self {
        Self {
            model: self.model.clone(),
            _target: PhantomData,
        }
    }
}

impl<M, T> FittedLinfaEstimator<M, T> {
    /// Borrow the underlying fitted `linfa` model.
    pub fn inner(&self) -> &M {
        &self.model
    }

    /// Consume the wrapper and return the underlying fitted `linfa` model.
    pub fn into_inner(self) -> M {
        self.model
    }
}

impl<P, M, E, T> Fit<Array2<f64>, Array1<T>> for LinfaEstimator<P, T, M, E>
where
    T: Clone,
    E: StdError + From<linfa::Error>,
    P: for<'a> LinfaFit<ArrayView2<'a, f64>, ArrayView1<'a, T>, E, Object = M>,
{
    type Fitted = FittedLinfaEstimator<M, T>;

    fn fit(&self, x: &Array2<f64>, y: &Array1<T>) -> Result<Self::Fitted> {
        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput(
                "LinfaEstimator requires non-empty input matrix".to_owned(),
            ));
        }
        if x.nrows() != y.len() {
            return Err(MlError::ShapeMismatch(format!(
                "X has {} rows but y has {}",
                x.nrows(),
                y.len()
            )));
        }
        let ds = DatasetBase::new(x.view(), y.view());
        let model = self
            .params
            .fit(&ds)
            .map_err(|e| MlError::External(e.to_string()))?;
        Ok(FittedLinfaEstimator {
            model,
            _target: PhantomData,
        })
    }
}

impl<M, T> Predict<Array2<f64>> for FittedLinfaEstimator<M, T>
where
    T: Clone,
    M: for<'a> LinfaPredict<&'a ArrayView2<'a, f64>, Array1<T>>,
{
    type Output = Array1<T>;

    fn predict(&self, x: &Array2<f64>) -> Result<Self::Output> {
        let view = x.view();
        Ok(self.model.predict(&view))
    }
}

impl<M, T> PredictOne<[f64]> for FittedLinfaEstimator<M, T>
where
    T: Clone,
    M: for<'a> LinfaPredict<&'a ArrayView2<'a, f64>, Array1<T>>,
{
    type Output = T;

    fn predict_one(&self, row: &[f64]) -> Result<Self::Output> {
        let view = ArrayView1::from(row)
            .into_shape_with_order((1, row.len()))
            .map_err(|e| MlError::ShapeMismatch(e.to_string()))?;
        let preds = self.model.predict(&view);
        preds
            .into_dimensionality::<Ix1>()
            .ok()
            .and_then(|arr| arr.first().cloned())
            .ok_or_else(|| MlError::External("linfa model returned empty prediction".to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use linfa_trees::DecisionTree;
    use mlkit_model_selection::{ClassificationMetric, StratifiedKFold, cross_val_score};
    use mlkit_pipeline::Pipeline;
    use mlkit_preprocessing::StandardScaler;

    #[test]
    fn linfa_decision_tree_runs_inside_mlkit_pipeline_and_cv() {
        let mut x = Array2::<f64>::zeros((40, 2));
        let mut y = Array1::<usize>::zeros(40);
        for i in 0..40 {
            if i < 20 {
                x[(i, 0)] = -2.0 + (i as f64) * 0.05;
                x[(i, 1)] = -1.0;
                y[i] = 0;
            } else {
                x[(i, 0)] = 2.0 + ((i - 20) as f64) * 0.05;
                x[(i, 1)] = 1.0;
                y[i] = 1;
            }
        }

        let pipe = Pipeline::new()
            .step(StandardScaler::new())
            .estimator(LinfaEstimator::new(
                DecisionTree::params().max_depth(Some(3)),
            ));

        let splits = StratifiedKFold::new(4)
            .shuffle(true)
            .seed(42)
            .split(&y)
            .unwrap();
        let cv = cross_val_score(&pipe, &x, &y, &splits, |yt, yp| {
            ClassificationMetric::Accuracy.score(yt, yp)
        })
        .unwrap();
        assert!(cv.mean > 0.95, "expected >95% CV accuracy, got {}", cv.mean);

        let fitted = pipe.fit(&x, &y).unwrap();
        assert_eq!(fitted.predict_one(&[2.5, 1.0][..]).unwrap(), 1);
    }
}
