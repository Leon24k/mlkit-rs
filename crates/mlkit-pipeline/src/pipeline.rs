//! Composable static pipelines ([`Pipeline`], [`EstimatorPipeline`], [`FittedPipeline`])
//! and enum-backed dynamic numeric preprocessing pipelines ([`NumericStep`], [`NumericPipeline`]).

use mlkit_core::{
    Fit, FitTransform, MlError, Predict, PredictOne, PredictProba, Result, Transform, TransformOne,
};
use mlkit_preprocessing::{
    FittedFunctionTransformer, FittedMinMaxScaler, FittedRobustScaler, FittedSimpleImputer,
    FittedStandardScaler, FittedVarianceThreshold, FunctionTransformer, MinMaxScaler, RobustScaler,
    SimpleImputer, StandardScaler, VarianceThreshold,
};
use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Identity pass-through step that starts a [`Pipeline`] builder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Identity;

impl<X: Clone, Y: ?Sized> Fit<X, Y> for Identity {
    type Fitted = Identity;

    fn fit(&self, _x: &X, _y: &Y) -> Result<Self::Fitted> {
        Ok(Identity)
    }
}

impl<X: Clone> Transform<X> for Identity {
    type Output = X;

    fn transform(&self, x: &X) -> Result<Self::Output> {
        Ok(x.clone())
    }
}

impl<R: ToOwned + ?Sized> TransformOne<R> for Identity {
    type Output = R::Owned;

    fn transform_one(&self, row: &R) -> Result<Self::Output> {
        Ok(row.to_owned())
    }
}

/// Composes a previous step `A` followed by an unsupervised transformer `B`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chain<A, B> {
    first: A,
    second: B,
}

/// Fitted counterpart to [`Chain`] (and [`SupervisedChain`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedChain<A, B> {
    first: A,
    second: B,
}

impl<A, B> FittedChain<A, B> {
    /// Reference to the first fitted stage.
    pub fn first(&self) -> &A {
        &self.first
    }

    /// Reference to the second fitted stage.
    pub fn second(&self) -> &B {
        &self.second
    }
}

impl<X, Y, A, B, Mid> Fit<X, Y> for Chain<A, B>
where
    X: ?Sized,
    Y: ?Sized,
    A: Fit<X, Y>,
    A::Fitted: Transform<X, Output = Mid>,
    B: Fit<Mid, ()>,
{
    type Fitted = FittedChain<A::Fitted, B::Fitted>;

    fn fit(&self, x: &X, y: &Y) -> Result<Self::Fitted> {
        let (first_fitted, mid) = self.first.fit_transform(x, y)?;
        let second_fitted = self.second.fit(&mid, &())?;
        Ok(FittedChain {
            first: first_fitted,
            second: second_fitted,
        })
    }
}

/// Composes a previous step `A` followed by a supervised transformer `B` (e.g., `SelectKBest`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupervisedChain<A, B> {
    first: A,
    second: B,
}

impl<X, Y, A, B, Mid> Fit<X, Y> for SupervisedChain<A, B>
where
    X: ?Sized,
    Y: ?Sized,
    A: Fit<X, Y>,
    A::Fitted: Transform<X, Output = Mid>,
    B: Fit<Mid, Y>,
{
    type Fitted = FittedChain<A::Fitted, B::Fitted>;

    fn fit(&self, x: &X, y: &Y) -> Result<Self::Fitted> {
        let (first_fitted, mid) = self.first.fit_transform(x, y)?;
        let second_fitted = self.second.fit(&mid, y)?;
        Ok(FittedChain {
            first: first_fitted,
            second: second_fitted,
        })
    }
}

impl<X, A, B, Mid> Transform<X> for FittedChain<A, B>
where
    X: ?Sized,
    A: Transform<X, Output = Mid>,
    B: Transform<Mid>,
{
    type Output = B::Output;

    fn transform(&self, x: &X) -> Result<Self::Output> {
        let mid = self.first.transform(x)?;
        self.second.transform(&mid)
    }
}

impl<R, A, B, Mid> TransformOne<R> for FittedChain<A, B>
where
    R: ?Sized,
    A: TransformOne<R, Output = Mid>,
    Mid: std::ops::Deref,
    B: TransformOne<Mid::Target>,
{
    type Output = B::Output;

    fn transform_one(&self, row: &R) -> Result<Self::Output> {
        let mid = self.first.transform_one(row)?;
        self.second.transform_one(&mid)
    }
}

/// Adapter that adapts an unsupervised `Fit<X, ()>` stage so it can start a supervised pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnsupervisedStep<T> {
    inner: T,
}

impl<X: ?Sized, Y: ?Sized, T: Fit<X, ()>> Fit<X, Y> for UnsupervisedStep<T> {
    type Fitted = T::Fitted;

    fn fit(&self, x: &X, _y: &Y) -> Result<Self::Fitted> {
        self.inner.fit(x, &())
    }
}

/// Fluent builder for chaining preprocessing steps and an optional terminal estimator.
///
/// # Example
/// ```ignore
/// let model = Pipeline::new()
///     .step(SimpleImputer::median())
///     .step(StandardScaler::new())
///     .estimator(RidgeRegression::new().alpha(1.0));
/// let fitted = model.fit(&x_train, &y_train)?;
/// let preds = fitted.predict(&x_test)?;
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pipeline<S> {
    stage: S,
}

impl Pipeline<Identity> {
    /// Start an empty transformer pipeline.
    pub fn new() -> Self {
        Self { stage: Identity }
    }

    /// Append the first unsupervised transformer step (`Fit<X, ()>`).
    pub fn step<T>(self, transformer: T) -> Pipeline<UnsupervisedStep<T>> {
        Pipeline {
            stage: UnsupervisedStep { inner: transformer },
        }
    }

    /// Append the first supervised transformer step (`Fit<X, Y>`, e.g., `SelectKBest`).
    pub fn supervised_step<T>(self, transformer: T) -> Pipeline<T> {
        Pipeline { stage: transformer }
    }
}

impl Default for Pipeline<Identity> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> Pipeline<S> {
    /// Append another unsupervised transformer step (`Fit<Mid, ()>`).
    pub fn then<T>(self, transformer: T) -> Pipeline<Chain<S, T>> {
        Pipeline {
            stage: Chain {
                first: self.stage,
                second: transformer,
            },
        }
    }

    /// Append a supervised transformer step (`Fit<Mid, Y>`, e.g., `SelectKBest`).
    pub fn then_supervised<T>(self, transformer: T) -> Pipeline<SupervisedChain<S, T>> {
        Pipeline {
            stage: SupervisedChain {
                first: self.stage,
                second: transformer,
            },
        }
    }

    /// Attach a terminal estimator to create a trainable [`EstimatorPipeline`].
    pub fn estimator<E>(self, estimator: E) -> EstimatorPipeline<S, E> {
        EstimatorPipeline {
            transformer: self.stage,
            estimator,
        }
    }
}

impl<X: ?Sized, Y: ?Sized, S: Fit<X, Y>> Fit<X, Y> for Pipeline<S> {
    type Fitted = S::Fitted;

    fn fit(&self, x: &X, y: &Y) -> Result<Self::Fitted> {
        self.stage.fit(x, y)
    }
}

/// An unfitted end-to-end pipeline consisting of a transformer chain `T` and an estimator `E`.
///
/// Implements [`Fit`] by borrowing `&self`, so it plugs directly into `cross_val_score`,
/// `GridSearchCV`, and `RandomizedSearchCV` with zero data leakage between folds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EstimatorPipeline<T, E> {
    transformer: T,
    estimator: E,
}

impl<T, E> EstimatorPipeline<T, E> {
    /// Construct directly from a transformer stage and a terminal estimator.
    pub fn new(transformer: T, estimator: E) -> Self {
        Self {
            transformer,
            estimator,
        }
    }
}

/// Fitted end-to-end pipeline holding both the fitted preprocessing chain and fitted estimator.
///
/// Supports batch [`Predict`], [`PredictProba`], single-row [`PredictOne`], and `serde`
/// serialization into a single self-contained production artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedPipeline<TF, EF> {
    transformer: TF,
    estimator: EF,
}

impl<TF, EF> FittedPipeline<TF, EF> {
    /// Reference to the fitted preprocessing stage.
    pub fn transformer(&self) -> &TF {
        &self.transformer
    }

    /// Reference to the fitted terminal estimator.
    pub fn estimator(&self) -> &EF {
        &self.estimator
    }

    /// Consume the pipeline and return its `(transformer, estimator)` components.
    pub fn into_parts(self) -> (TF, EF) {
        (self.transformer, self.estimator)
    }
}

impl<X, Y, T, E, Mid> Fit<X, Y> for EstimatorPipeline<T, E>
where
    X: ?Sized,
    Y: ?Sized,
    T: Fit<X, Y>,
    T::Fitted: Transform<X, Output = Mid>,
    E: Fit<Mid, Y>,
{
    type Fitted = FittedPipeline<T::Fitted, E::Fitted>;

    fn fit(&self, x: &X, y: &Y) -> Result<Self::Fitted> {
        let (fitted_t, mid) = self.transformer.fit_transform(x, y)?;
        let fitted_e = self.estimator.fit(&mid, y)?;
        Ok(FittedPipeline {
            transformer: fitted_t,
            estimator: fitted_e,
        })
    }
}

impl<X, TF, EF, Mid> Predict<X> for FittedPipeline<TF, EF>
where
    X: ?Sized,
    TF: Transform<X, Output = Mid>,
    EF: Predict<Mid>,
{
    type Output = EF::Output;

    fn predict(&self, x: &X) -> Result<Self::Output> {
        let mid = self.transformer.transform(x)?;
        self.estimator.predict(&mid)
    }
}

impl<X, TF, EF, Mid> PredictProba<X> for FittedPipeline<TF, EF>
where
    X: ?Sized,
    TF: Transform<X, Output = Mid>,
    EF: PredictProba<Mid>,
{
    fn predict_proba(&self, x: &X) -> Result<Array2<f64>> {
        let mid = self.transformer.transform(x)?;
        self.estimator.predict_proba(&mid)
    }
}

impl<R, TF, EF, Mid> PredictOne<R> for FittedPipeline<TF, EF>
where
    R: ?Sized,
    TF: TransformOne<R, Output = Mid>,
    Mid: std::ops::Deref,
    EF: PredictOne<Mid::Target>,
{
    type Output = EF::Output;

    fn predict_one(&self, row: &R) -> Result<Self::Output> {
        let mid = self.transformer.transform_one(row)?;
        self.estimator.predict_one(&mid)
    }
}

// ---------------------------------------------------------------------------
// Dynamic enum-backed numeric pipeline (fully serde-serializable & GridSearch-friendly)
// ---------------------------------------------------------------------------

/// Enum of built-in numeric preprocessing steps enabling runtime pipeline composition
/// and hyperparameter search over preprocessor choices without `dyn` serialization limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum NumericStep {
    /// Leave numeric features unchanged.
    Passthrough,
    /// Fill missing `NaN` values.
    SimpleImputer(SimpleImputer),
    /// Standardize features to zero mean and unit variance.
    StandardScaler(StandardScaler),
    /// Scale features linearly to a target range.
    MinMaxScaler(MinMaxScaler),
    /// Scale features robustly using median and IQR.
    RobustScaler(RobustScaler),
    /// Drop low-variance features.
    VarianceThreshold(VarianceThreshold),
    /// Apply a stateless element-wise math operation.
    Function(FunctionTransformer),
}

/// Fitted counterpart of [`NumericStep`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FittedNumericStep {
    /// No-op pass-through.
    Passthrough,
    /// Fitted [`SimpleImputer`].
    SimpleImputer(FittedSimpleImputer),
    /// Fitted [`StandardScaler`].
    StandardScaler(FittedStandardScaler),
    /// Fitted [`MinMaxScaler`].
    MinMaxScaler(FittedMinMaxScaler),
    /// Fitted [`RobustScaler`].
    RobustScaler(FittedRobustScaler),
    /// Fitted [`VarianceThreshold`].
    VarianceThreshold(FittedVarianceThreshold),
    /// Fitted [`FunctionTransformer`].
    Function(FittedFunctionTransformer),
}

impl Fit<Array2<f64>> for NumericStep {
    type Fitted = FittedNumericStep;

    fn fit(&self, x: &Array2<f64>, _y: &()) -> Result<Self::Fitted> {
        Ok(match self {
            Self::Passthrough => FittedNumericStep::Passthrough,
            Self::SimpleImputer(s) => FittedNumericStep::SimpleImputer(s.fit(x, &())?),
            Self::StandardScaler(s) => FittedNumericStep::StandardScaler(s.fit(x, &())?),
            Self::MinMaxScaler(s) => FittedNumericStep::MinMaxScaler(s.fit(x, &())?),
            Self::RobustScaler(s) => FittedNumericStep::RobustScaler(s.fit(x, &())?),
            Self::VarianceThreshold(s) => FittedNumericStep::VarianceThreshold(s.fit(x, &())?),
            Self::Function(s) => FittedNumericStep::Function(s.fit(x, &())?),
        })
    }
}

impl Transform<Array2<f64>> for FittedNumericStep {
    type Output = Array2<f64>;

    fn transform(&self, x: &Array2<f64>) -> Result<Self::Output> {
        match self {
            Self::Passthrough => Ok(x.clone()),
            Self::SimpleImputer(s) => s.transform(x),
            Self::StandardScaler(s) => s.transform(x),
            Self::MinMaxScaler(s) => s.transform(x),
            Self::RobustScaler(s) => s.transform(x),
            Self::VarianceThreshold(s) => s.transform(x),
            Self::Function(s) => s.transform(x),
        }
    }
}

impl TransformOne<[f64]> for FittedNumericStep {
    type Output = Vec<f64>;

    fn transform_one(&self, row: &[f64]) -> Result<Self::Output> {
        match self {
            Self::Passthrough => Ok(row.to_vec()),
            Self::SimpleImputer(s) => s.transform_one(row),
            Self::StandardScaler(s) => s.transform_one(row),
            Self::MinMaxScaler(s) => s.transform_one(row),
            Self::RobustScaler(s) => s.transform_one(row),
            Self::VarianceThreshold(s) => s.transform_one(row),
            Self::Function(s) => s.transform_one(row),
        }
    }
}

/// Dynamic sequence of [`NumericStep`]s that can be configured at runtime, tuned in
/// `GridSearchCV`, and serialized with `serde`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NumericPipeline {
    steps: Vec<(String, NumericStep)>,
}

impl NumericPipeline {
    /// Create an empty [`NumericPipeline`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a named [`NumericStep`] to the pipeline.
    pub fn step(mut self, name: impl Into<String>, step: NumericStep) -> Self {
        self.steps.push((name.into(), step));
        self
    }

    /// Shorthand to append a [`SimpleImputer`].
    pub fn imputer(self, imputer: SimpleImputer) -> Self {
        self.step("imputer", NumericStep::SimpleImputer(imputer))
    }

    /// Shorthand to append a [`StandardScaler`].
    pub fn standard_scaler(self) -> Self {
        self.step(
            "standard_scaler",
            NumericStep::StandardScaler(StandardScaler::new()),
        )
    }

    /// Shorthand to append a [`MinMaxScaler`].
    pub fn minmax_scaler(self) -> Self {
        self.step(
            "minmax_scaler",
            NumericStep::MinMaxScaler(MinMaxScaler::new()),
        )
    }

    /// Shorthand to append a [`RobustScaler`].
    pub fn robust_scaler(self) -> Self {
        self.step(
            "robust_scaler",
            NumericStep::RobustScaler(RobustScaler::new()),
        )
    }

    /// Configured `(name, step)` list.
    pub fn steps(&self) -> &[(String, NumericStep)] {
        &self.steps
    }
}

/// Fitted state of [`NumericPipeline`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedNumericPipeline {
    n_input_features: usize,
    n_output_features: usize,
    steps: Vec<(String, FittedNumericStep)>,
}

impl FittedNumericPipeline {
    /// Number of numeric columns expected as input.
    pub fn n_input_features(&self) -> usize {
        self.n_input_features
    }

    /// Number of numeric columns emitted after all steps.
    pub fn n_output_features(&self) -> usize {
        self.n_output_features
    }
}

impl Fit<Array2<f64>> for NumericPipeline {
    type Fitted = FittedNumericPipeline;

    fn fit(&self, x: &Array2<f64>, _y: &()) -> Result<Self::Fitted> {
        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput(
                "NumericPipeline requires non-empty input matrix".to_owned(),
            ));
        }
        let n_input_features = x.ncols();
        let mut current = x.clone();
        let mut fitted_steps = Vec::with_capacity(self.steps.len());
        for (name, step) in &self.steps {
            let (fitted, next) = step.fit_transform(&current, &())?;
            current = next;
            fitted_steps.push((name.clone(), fitted));
        }
        Ok(FittedNumericPipeline {
            n_input_features,
            n_output_features: current.ncols(),
            steps: fitted_steps,
        })
    }
}

impl Transform<Array2<f64>> for FittedNumericPipeline {
    type Output = Array2<f64>;

    fn transform(&self, x: &Array2<f64>) -> Result<Self::Output> {
        if x.ncols() != self.n_input_features {
            return Err(MlError::ShapeMismatch(format!(
                "NumericPipeline expected {} features, got {}",
                self.n_input_features,
                x.ncols()
            )));
        }
        let mut current = x.clone();
        for (_, step) in &self.steps {
            current = step.transform(&current)?;
        }
        Ok(current)
    }
}

impl TransformOne<[f64]> for FittedNumericPipeline {
    type Output = Vec<f64>;

    fn transform_one(&self, row: &[f64]) -> Result<Self::Output> {
        if row.len() != self.n_input_features {
            return Err(MlError::ShapeMismatch(format!(
                "NumericPipeline expected {} features, got {}",
                self.n_input_features,
                row.len()
            )));
        }
        let mut current = row.to_vec();
        for (_, step) in &self.steps {
            current = step.transform_one(&current)?;
        }
        Ok(current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn static_pipeline_chains_imputer_and_scaler() {
        let x = array![[1.0, 10.0], [f64::NAN, 20.0], [3.0, 30.0]];
        let pipe = Pipeline::new()
            .step(SimpleImputer::mean())
            .then(StandardScaler::new());
        let (fitted, out) = pipe.fit_transform(&x, &()).unwrap();
        assert!((out[(1, 0)]).abs() < 1e-12); // imputed to 2.0 -> standardized to 0.0
        let one = fitted.transform_one(&[f64::NAN, 20.0][..]).unwrap();
        assert!((one[0]).abs() < 1e-12);
        assert!((one[1]).abs() < 1e-12);
    }

    #[test]
    fn numeric_pipeline_serde_roundtrip() {
        let x = array![[1.0, 100.0], [2.0, 200.0], [3.0, 300.0]];
        let pipe = NumericPipeline::new()
            .imputer(SimpleImputer::median())
            .standard_scaler();
        let fitted = pipe.fit(&x, &()).unwrap();
        let json = serde_json::to_string(&fitted).unwrap();
        let restored: FittedNumericPipeline = serde_json::from_str(&json).unwrap();
        assert_eq!(
            fitted.transform(&x).unwrap(),
            restored.transform(&x).unwrap()
        );
    }
}
