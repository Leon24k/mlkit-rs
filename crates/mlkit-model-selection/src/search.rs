//! Parallel hyperparameter optimization: [`GridSearchCV`] and [`RandomizedSearchCV`].
//!
//! Instead of Python's stringly-typed `set_params(**kwargs)`, `mlkit-rs` uses a
//! **compile-time-typed parameter struct + factory closure**, allowing tuning across
//! any estimator or pipeline (including preprocessing choices and Linfa adapters)
//! with full `rayon` parallelism and automatic best-model refitting.

use mlkit_core::{Fit, MlError, Predict, Result, SampleSet, TargetSet};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cv::CvSummary;
use crate::split::Split;

/// One evaluated candidate in [`SearchResult::cv_results`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CvResultRow<P> {
    /// 1-based rank (`1` is the best score).
    pub rank: usize,
    /// Hyperparameter configuration evaluated.
    pub params: P,
    /// Mean cross-validation score.
    pub mean_test_score: f64,
    /// Standard deviation of cross-validation scores.
    pub std_test_score: f64,
    /// Raw per-fold scores.
    pub fold_scores: Vec<f64>,
}

/// Result of [`GridSearchCV::fit`] or [`RandomizedSearchCV::fit`].
#[derive(Debug, Clone)]
pub struct SearchResult<F, P> {
    /// Winning hyperparameter configuration.
    pub best_params: P,
    /// Mean cross-validation score achieved by `best_params`.
    pub best_score: f64,
    /// Best estimator refitted on the entire `(x, y)` dataset (when `refit = true`).
    pub best_estimator: Option<F>,
    /// All evaluated candidates sorted by descending `mean_test_score`.
    pub cv_results: Vec<CvResultRow<P>>,
}

/// Exhaustive parallel grid search over a typed list of hyperparameter candidates.
///
/// # Example
/// ```ignore
/// let search = GridSearchCV::new(|&(alpha, with_mean): &(f64, bool)| {
///     Pipeline::new()
///         .step(StandardScaler::new().with_mean(with_mean))
///         .estimator(RidgeRegression::new().alpha(alpha))
/// })
/// .param_grid(cartesian2(&[0.01, 0.1, 1.0, 10.0], &[true, false]))
/// .refit(true);
/// let result = search.fit(&x, &y, &splits, |yt, yp| RegressionMetric::R2.score(yt, yp))?;
/// ```
pub struct GridSearchCV<P, E, F> {
    factory: F,
    candidates: Vec<P>,
    refit: bool,
    _marker: std::marker::PhantomData<E>,
}

impl<P, E, F> GridSearchCV<P, E, F>
where
    F: Fn(&P) -> E + Sync,
{
    /// Create a [`GridSearchCV`] from a closure mapping `&Params -> Estimator`.
    pub fn new(factory: F) -> Self {
        Self {
            factory,
            candidates: Vec::new(),
            refit: true,
            _marker: std::marker::PhantomData,
        }
    }

    /// Supply the explicit grid of candidate parameter configurations.
    pub fn param_grid(mut self, candidates: Vec<P>) -> Self {
        self.candidates = candidates;
        self
    }

    /// Whether to refit the best hyperparameter configuration on the full dataset (default: `true`).
    pub fn refit(mut self, refit: bool) -> Self {
        self.refit = refit;
        self
    }

    /// Run parallel cross-validation over all candidates and return [`SearchResult`].
    pub fn fit<X, Y, S>(
        &self,
        x: &X,
        y: &Y,
        splits: &[Split],
        scorer: S,
    ) -> Result<SearchResult<E::Fitted, P>>
    where
        P: Clone + Send + Sync,
        X: SampleSet + Sync,
        Y: TargetSet + Sync,
        E: Fit<X, Y> + Send + Sync,
        E::Fitted: Predict<X, Output = Y>,
        S: Fn(&Y, &Y) -> Result<f64> + Sync,
    {
        evaluate_candidates(
            &self.factory,
            &self.candidates,
            x,
            y,
            splits,
            scorer,
            self.refit,
        )
    }
}

/// Randomized parallel hyperparameter search over a parameter sampler closure.
pub struct RandomizedSearchCV<P, E, F, G> {
    factory: F,
    sampler: G,
    n_iter: usize,
    seed: u64,
    refit: bool,
    _marker: std::marker::PhantomData<(P, E)>,
}

impl<P, E, F, G> RandomizedSearchCV<P, E, F, G>
where
    F: Fn(&P) -> E + Sync,
    G: Fn(&mut ChaCha8Rng) -> P,
{
    /// Create a [`RandomizedSearchCV`] from a model `factory` and parameter `sampler`.
    pub fn new(factory: F, sampler: G, n_iter: usize) -> Self {
        Self {
            factory,
            sampler,
            n_iter,
            seed: 42,
            refit: true,
            _marker: std::marker::PhantomData,
        }
    }

    /// Set the deterministic seed used to draw candidate parameter configurations.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Whether to refit the winning configuration on the full dataset (default: `true`).
    pub fn refit(mut self, refit: bool) -> Self {
        self.refit = refit;
        self
    }

    /// Sample `n_iter` configurations, evaluate all in parallel via `rayon`, and return [`SearchResult`].
    pub fn fit<X, Y, S>(
        &self,
        x: &X,
        y: &Y,
        splits: &[Split],
        scorer: S,
    ) -> Result<SearchResult<E::Fitted, P>>
    where
        P: Clone + Send + Sync,
        X: SampleSet + Sync,
        Y: TargetSet + Sync,
        E: Fit<X, Y> + Send + Sync,
        E::Fitted: Predict<X, Output = Y>,
        S: Fn(&Y, &Y) -> Result<f64> + Sync,
    {
        if self.n_iter == 0 {
            return Err(MlError::invalid_param(
                "n_iter",
                "RandomizedSearchCV requires n_iter >= 1",
            ));
        }
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let candidates: Vec<P> = (0..self.n_iter).map(|_| (self.sampler)(&mut rng)).collect();
        evaluate_candidates(&self.factory, &candidates, x, y, splits, scorer, self.refit)
    }
}

/// Build the cartesian product of two hyperparameter slices for [`GridSearchCV`].
pub fn cartesian2<A: Clone, B: Clone>(a: &[A], b: &[B]) -> Vec<(A, B)> {
    let mut out = Vec::with_capacity(a.len() * b.len());
    for va in a {
        for vb in b {
            out.push((va.clone(), vb.clone()));
        }
    }
    out
}

/// Build the cartesian product of three hyperparameter slices for [`GridSearchCV`].
pub fn cartesian3<A: Clone, B: Clone, C: Clone>(a: &[A], b: &[B], c: &[C]) -> Vec<(A, B, C)> {
    let mut out = Vec::with_capacity(a.len() * b.len() * c.len());
    for va in a {
        for vb in b {
            for vc in c {
                out.push((va.clone(), vb.clone(), vc.clone()));
            }
        }
    }
    out
}

pub(crate) fn evaluate_candidates<P, X, Y, E, F, S>(
    factory: &F,
    candidates: &[P],
    x: &X,
    y: &Y,
    splits: &[Split],
    scorer: S,
    refit: bool,
) -> Result<SearchResult<E::Fitted, P>>
where
    P: Clone + Send + Sync,
    X: SampleSet + Sync,
    Y: TargetSet + Sync,
    E: Fit<X, Y> + Send + Sync,
    E::Fitted: Predict<X, Output = Y>,
    F: Fn(&P) -> E + Sync,
    S: Fn(&Y, &Y) -> Result<f64> + Sync,
{
    if candidates.is_empty() {
        return Err(MlError::EmptyInput(
            "parameter grid / candidate list cannot be empty".to_owned(),
        ));
    }
    if splits.is_empty() {
        return Err(MlError::InvalidSplit("splits cannot be empty".to_owned()));
    }

    // Pre-materialize fold slices once so we do not re-slice X/Y per candidate
    let materialized: Result<Vec<(X, Y, X, Y)>> = splits
        .iter()
        .map(|s| {
            Ok((
                x.select_rows(&s.train)?,
                y.select_indices(&s.train)?,
                x.select_rows(&s.test)?,
                y.select_indices(&s.test)?,
            ))
        })
        .collect();
    let folds = materialized?;

    let mut rows: Vec<CvResultRow<P>> = candidates
        .par_iter()
        .map(|params| -> Result<CvResultRow<P>> {
            let estimator = factory(params);
            let mut fold_scores = Vec::with_capacity(folds.len());
            for (x_tr, y_tr, x_te, y_te) in &folds {
                let fitted = estimator.fit(x_tr, y_tr)?;
                let preds = fitted.predict(x_te)?;
                fold_scores.push(scorer(y_te, &preds)?);
            }
            let summary = CvSummary::from_scores(fold_scores)?;
            Ok(CvResultRow {
                rank: 0,
                params: params.clone(),
                mean_test_score: summary.mean,
                std_test_score: summary.std,
                fold_scores: summary.fold_scores,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    rows.sort_by(|a, b| b.mean_test_score.total_cmp(&a.mean_test_score));
    for (idx, row) in rows.iter_mut().enumerate() {
        row.rank = idx + 1;
    }

    let best_params = rows[0].params.clone();
    let best_score = rows[0].mean_test_score;
    let best_estimator = if refit {
        let best_model = factory(&best_params);
        Some(best_model.fit(x, y)?)
    } else {
        None
    };

    Ok(SearchResult {
        best_params,
        best_score,
        best_estimator,
        cv_results: rows,
    })
}

#[cfg(test)]
mod tests {
    use crate::{Choice, IntUniform, LogUniform, ParamSpace, SearchRng};
    use rand::SeedableRng;

    #[derive(Debug, Clone, PartialEq, ParamSpace)]
    #[param_space(crate = "crate")]
    struct P {
        depth: usize,
        lr: f64,
        loss: &'static str,
    }

    #[test]
    fn derived_grid_is_cartesian_and_space_samples() {
        let grid = P::grid()
            .depth([2, 3])
            .lr([0.1, 0.2, 0.3])
            .loss(["sq"])
            .build()
            .unwrap();
        assert_eq!(grid.len(), 6);
        assert_eq!(
            grid[0],
            P {
                depth: 2,
                lr: 0.1,
                loss: "sq"
            }
        );
        assert_eq!(
            grid[5],
            P {
                depth: 3,
                lr: 0.3,
                loss: "sq"
            }
        );
        assert!(P::grid().depth([1]).build().is_err());

        let sampler = P::space()
            .depth(IntUniform::new(1, 4))
            .lr(LogUniform::new(1e-3, 1.0))
            .loss(Choice::new(["sq", "huber"]))
            .build()
            .unwrap();
        let mut rng = SearchRng::seed_from_u64(0);
        for _ in 0..50 {
            let p = sampler(&mut rng);
            assert!((1..=4).contains(&p.depth) && (1e-3..1.0).contains(&p.lr));
        }
        assert!(P::space().depth(IntUniform::new(1, 2)).build().is_err());
    }

    // Field names that match the macro's own locals (`out`, `rng`), a trait method the
    // generated code calls (`default`), or need a raw identifier. A cfg'd-out field is
    // stripped before the derive sees it.
    #[derive(Debug, Clone, PartialEq, ParamSpace)]
    #[param_space(crate = "crate")]
    struct Clash {
        out: usize,
        rng: usize,
        default: usize,
        r#type: usize,
        #[cfg(any())]
        gone: usize,
    }

    #[test]
    fn derive_handles_field_names_that_shadow_its_locals() {
        let grid = Clash::grid()
            .out([1, 2])
            .rng([3])
            .default([5])
            .r#type([4])
            .build()
            .unwrap();
        assert_eq!(grid.len(), 2);
        assert_eq!(
            grid[1],
            Clash {
                out: 2,
                rng: 3,
                default: 5,
                r#type: 4
            }
        );
        // Missing-field errors name the field without the `r#` prefix.
        let err = Clash::grid()
            .out([1])
            .rng([3])
            .default([5])
            .build()
            .unwrap_err();
        assert!(err.to_string().contains("type") && !err.to_string().contains("r#"));

        let sampler = Clash::space()
            .out(IntUniform::new(1, 4))
            .rng(IntUniform::new(5, 9))
            .default(Choice::new([6]))
            .r#type(Choice::new([7]))
            .build()
            .unwrap();
        let mut rng = SearchRng::seed_from_u64(0);
        let c = sampler(&mut rng);
        assert!(
            (1..=4).contains(&c.out) && (5..=9).contains(&c.rng) && c.default == 6 && c.r#type == 7
        );
    }
}
