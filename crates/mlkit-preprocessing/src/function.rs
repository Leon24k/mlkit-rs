//! Stateless, serializable element-wise numeric transformations ([`FunctionTransformer`]).

use mlkit_core::{Fit, MlError, Result, Transform, TransformOne};
use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Built-in element-wise numeric operations that serialize cleanly via `serde`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ElementwiseOp {
    /// Natural logarithm of `1 + x` (`(1 + x).ln()`). Requires `x > -1.0`.
    Log1p,
    /// Signed log transform: `x.signum() * (1.0 + x.abs()).ln()`. Safe for negative numbers.
    SignedLog1p,
    /// Square root of non-negative values (`x.max(0.0).sqrt()`).
    Sqrt,
    /// Absolute value (`x.abs()`).
    Abs,
    /// Clamp every value into `[min, max]`.
    Clip {
        /// Lower clamp bound.
        min: f64,
        /// Upper clamp bound.
        max: f64,
    },
}

impl ElementwiseOp {
    #[inline]
    fn apply(self, v: f64) -> Result<f64> {
        match self {
            Self::Log1p => {
                if v <= -1.0 {
                    return Err(MlError::InvalidData(format!(
                        "Log1p requires value > -1.0, got {v}"
                    )));
                }
                Ok(v.ln_1p())
            }
            Self::SignedLog1p => Ok(v.signum() * v.abs().ln_1p()),
            Self::Sqrt => {
                if v < 0.0 {
                    return Err(MlError::InvalidData(format!(
                        "Sqrt requires non-negative value, got {v}"
                    )));
                }
                Ok(v.sqrt())
            }
            Self::Abs => Ok(v.abs()),
            Self::Clip { min, max } => Ok(v.clamp(min, max)),
        }
    }
}

/// Stateless element-wise transformer that participates cleanly in `Pipeline` and `serde`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FunctionTransformer {
    op: ElementwiseOp,
}

impl FunctionTransformer {
    /// Create a [`FunctionTransformer`] applying `op` to every entry.
    pub fn new(op: ElementwiseOp) -> Self {
        Self { op }
    }
}

/// Fitted state of [`FunctionTransformer`] (validates feature count on transform).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FittedFunctionTransformer {
    n_features: usize,
    op: ElementwiseOp,
}

impl Fit<Array2<f64>> for FunctionTransformer {
    type Fitted = FittedFunctionTransformer;

    fn fit(&self, x: &Array2<f64>, _y: &()) -> Result<Self::Fitted> {
        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput(
                "FunctionTransformer requires non-empty input matrix".to_owned(),
            ));
        }
        if let ElementwiseOp::Clip { min, max } = self.op
            && min > max
        {
            return Err(MlError::invalid_param("clip", "min must be <= max"));
        }
        Ok(FittedFunctionTransformer {
            n_features: x.ncols(),
            op: self.op,
        })
    }
}

impl Transform<Array2<f64>> for FittedFunctionTransformer {
    type Output = Array2<f64>;

    fn transform(&self, x: &Array2<f64>) -> Result<Self::Output> {
        if x.ncols() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "FunctionTransformer expected {} features, got {}",
                self.n_features,
                x.ncols()
            )));
        }
        let mut out = x.clone();
        for v in &mut out {
            *v = self.op.apply(*v)?;
        }
        Ok(out)
    }
}

impl TransformOne<[f64]> for FittedFunctionTransformer {
    type Output = Vec<f64>;

    fn transform_one(&self, row: &[f64]) -> Result<Self::Output> {
        if row.len() != self.n_features {
            return Err(MlError::ShapeMismatch(format!(
                "FunctionTransformer expected {} features, got {}",
                self.n_features,
                row.len()
            )));
        }
        row.iter().map(|&v| self.op.apply(v)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn every_op_matches_its_definition_and_rejects_bad_input() {
        let x = array![[0.0, 3.0], [1.0, 8.0]];
        let run = |op| FunctionTransformer::new(op).fit(&x, &()).unwrap();

        assert_eq!(
            run(ElementwiseOp::Sqrt)
                .transform(&array![[4.0, 9.0]])
                .unwrap(),
            array![[2.0, 3.0]]
        );
        assert_eq!(
            run(ElementwiseOp::Abs).transform_one(&[-2.0, 2.0]).unwrap(),
            vec![2.0, 2.0]
        );
        assert_eq!(
            run(ElementwiseOp::Clip { min: 0.0, max: 1.0 })
                .transform_one(&[-5.0, 5.0])
                .unwrap(),
            vec![0.0, 1.0]
        );
        let log = run(ElementwiseOp::Log1p)
            .transform_one(&[0.0, 1.0])
            .unwrap();
        assert!(log[0].abs() < 1e-12 && (log[1] - 2f64.ln()).abs() < 1e-12);
        let signed = run(ElementwiseOp::SignedLog1p)
            .transform_one(&[-1.0, 1.0])
            .unwrap();
        assert!((signed[0] + signed[1]).abs() < 1e-12 && signed[1] > 0.0);

        // Domain errors, shape errors, bad configuration.
        assert!(
            run(ElementwiseOp::Log1p)
                .transform_one(&[-1.0, 0.0])
                .is_err()
        );
        assert!(
            run(ElementwiseOp::Sqrt)
                .transform(&array![[-1.0, 0.0]])
                .is_err()
        );
        assert!(run(ElementwiseOp::Abs).transform(&array![[1.0]]).is_err());
        assert!(run(ElementwiseOp::Abs).transform_one(&[1.0]).is_err());
        assert!(
            FunctionTransformer::new(ElementwiseOp::Clip { min: 1.0, max: 0.0 })
                .fit(&x, &())
                .is_err()
        );
        assert!(
            FunctionTransformer::new(ElementwiseOp::Abs)
                .fit(&Array2::zeros((0, 2)), &())
                .is_err()
        );
    }
}
