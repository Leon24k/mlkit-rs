//! Successive-halving hyperparameter search: [`HalvingGridSearchCV`] and
//! [`HalvingRandomSearchCV`] (`sklearn.model_selection.HalvingGridSearchCV`).
//!
//! Every candidate starts on a small training budget (`min_resources` rows per fold);
//! after each round only the best `1 / factor` survive and the budget grows by
//! `factor`, so most compute goes to promising configurations.

use mlkit_core::{Fit, MlError, Predict, Result, SampleSet, TargetSet};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::search::{CvResultRow, evaluate_candidates};
use crate::split::{Split, shuffle_slice};

/// One successive-halving round.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HalvingIteration<P> {
    /// Training rows used per fold in this round (before the fold's own cap).
    pub n_resources: usize,
    /// Candidates evaluated this round, best first.
    pub results: Vec<CvResultRow<P>>,
}

/// Result of a successive-halving search.
#[derive(Debug, Clone)]
pub struct HalvingSearchResult<F, P> {
    /// Best configuration of the final round.
    pub best_params: P,
    /// Its mean CV score in the final round.
    pub best_score: f64,
    /// Best configuration refitted on all data (when `refit = true`).
    pub best_estimator: Option<F>,
    /// Every round, in order.
    pub iterations: Vec<HalvingIteration<P>>,
}

/// Budget settings shared by both halving searches.
#[derive(Debug, Clone, Copy)]
struct Halving {
    factor: usize,
    min_resources: Option<usize>,
    seed: u64,
    refit: bool,
}

impl Default for Halving {
    fn default() -> Self {
        Self {
            factor: 3,
            min_resources: None,
            seed: 42,
            refit: true,
        }
    }
}

impl Halving {
    fn run<P, E, F, X, Y, S>(
        &self,
        factory: &F,
        mut candidates: Vec<P>,
        x: &X,
        y: &Y,
        splits: &[Split],
        scorer: &S,
    ) -> Result<HalvingSearchResult<E::Fitted, P>>
    where
        P: Clone + Send + Sync,
        X: SampleSet + Sync,
        Y: TargetSet + Sync,
        E: Fit<X, Y> + Send + Sync,
        E::Fitted: Predict<X, Output = Y>,
        F: Fn(&P) -> E + Sync,
        S: Fn(&Y, &Y) -> Result<f64> + Sync,
    {
        if self.factor < 2 {
            return Err(MlError::invalid_param("factor", "must be >= 2"));
        }
        if candidates.is_empty() {
            return Err(MlError::EmptyInput(
                "candidate list cannot be empty".to_owned(),
            ));
        }
        if splits.is_empty() {
            return Err(MlError::InvalidSplit("splits cannot be empty".to_owned()));
        }
        let max_resources = splits.iter().map(|s| s.train.len()).max().unwrap_or(0);
        // Rounds needed to shrink the pool to one candidate.
        let mut n_rounds = 1;
        let mut pool = candidates.len();
        while pool > 1 {
            pool = pool.div_ceil(self.factor);
            n_rounds += 1;
        }
        n_rounds -= 1;
        let n_rounds = n_rounds.max(1);
        // "exhaust": the last round uses every training row.
        let min_resources = self
            .min_resources
            .unwrap_or_else(|| max_resources / self.factor.pow(n_rounds as u32 - 1))
            .clamp(1, max_resources.max(1));

        // One fixed shuffle per fold so each round's subset extends the previous one.
        let shuffled: Vec<Split> = splits
            .iter()
            .enumerate()
            .map(|(k, s)| {
                let mut train = s.train.clone();
                shuffle_slice(&mut train, self.seed.wrapping_add(k as u64));
                Split {
                    train,
                    test: s.test.clone(),
                }
            })
            .collect();

        let mut iterations = Vec::new();
        let mut n_resources = min_resources;
        loop {
            let last = candidates.len() == 1 || n_resources >= max_resources;
            let round_splits: Vec<Split> = shuffled
                .iter()
                .map(|s| Split {
                    train: s.train[..n_resources.min(s.train.len())].to_vec(),
                    test: s.test.clone(),
                })
                .collect();
            let mut out =
                evaluate_candidates(factory, &candidates, x, y, &round_splits, scorer, false)?;
            iterations.push(HalvingIteration {
                n_resources,
                results: std::mem::take(&mut out.cv_results),
            });
            if last {
                break;
            }
            let keep = candidates.len().div_ceil(self.factor);
            candidates = iterations
                .last()
                .expect("just pushed")
                .results
                .iter()
                .take(keep)
                .map(|r| r.params.clone())
                .collect();
            n_resources = n_resources.saturating_mul(self.factor).min(max_resources);
        }

        let best = &iterations.last().expect("at least one round").results[0];
        let (best_params, best_score) = (best.params.clone(), best.mean_test_score);
        let best_estimator = if self.refit {
            Some(factory(&best_params).fit(x, y)?)
        } else {
            None
        };
        Ok(HalvingSearchResult {
            best_params,
            best_score,
            best_estimator,
            iterations,
        })
    }
}

macro_rules! halving_builder_methods {
    () => {
        /// Survivor ratio and budget growth per round (default `3`).
        pub fn factor(mut self, factor: usize) -> Self {
            self.halving.factor = factor;
            self
        }

        /// Training rows per fold in the first round. Default: chosen so the final
        /// round uses all training rows ("exhaust").
        pub fn min_resources(mut self, n: usize) -> Self {
            self.halving.min_resources = Some(n);
            self
        }

        /// Seed for the per-fold training-row subsampling (default `42`).
        pub fn seed(mut self, seed: u64) -> Self {
            self.halving.seed = seed;
            self
        }

        /// Refit the winner on the full dataset (default `true`).
        pub fn refit(mut self, refit: bool) -> Self {
            self.halving.refit = refit;
            self
        }
    };
}

/// Successive-halving search over an explicit candidate grid.
pub struct HalvingGridSearchCV<P, E, F> {
    factory: F,
    candidates: Vec<P>,
    halving: Halving,
    _marker: std::marker::PhantomData<E>,
}

impl<P, E, F> HalvingGridSearchCV<P, E, F>
where
    F: Fn(&P) -> E + Sync,
{
    /// Create from a closure mapping `&Params -> Estimator`.
    pub fn new(factory: F) -> Self {
        Self {
            factory,
            candidates: Vec::new(),
            halving: Halving::default(),
            _marker: std::marker::PhantomData,
        }
    }

    /// Candidate configurations (e.g. from `#[derive(ParamSpace)]` `Grid::build()`).
    pub fn param_grid(mut self, candidates: Vec<P>) -> Self {
        self.candidates = candidates;
        self
    }

    halving_builder_methods!();

    /// Run successive halving over `splits`.
    pub fn fit<X, Y, S>(
        &self,
        x: &X,
        y: &Y,
        splits: &[Split],
        scorer: S,
    ) -> Result<HalvingSearchResult<E::Fitted, P>>
    where
        P: Clone + Send + Sync,
        X: SampleSet + Sync,
        Y: TargetSet + Sync,
        E: Fit<X, Y> + Send + Sync,
        E::Fitted: Predict<X, Output = Y>,
        S: Fn(&Y, &Y) -> Result<f64> + Sync,
    {
        self.halving.run(
            &self.factory,
            self.candidates.clone(),
            x,
            y,
            splits,
            &scorer,
        )
    }
}

/// Successive-halving search over `n_candidates` sampled configurations.
pub struct HalvingRandomSearchCV<P, E, F, G> {
    factory: F,
    sampler: G,
    n_candidates: usize,
    halving: Halving,
    _marker: std::marker::PhantomData<(P, E)>,
}

impl<P, E, F, G> HalvingRandomSearchCV<P, E, F, G>
where
    F: Fn(&P) -> E + Sync,
    G: Fn(&mut ChaCha8Rng) -> P,
{
    /// Create from a model `factory`, a parameter `sampler`, and the initial pool size.
    pub fn new(factory: F, sampler: G, n_candidates: usize) -> Self {
        Self {
            factory,
            sampler,
            n_candidates,
            halving: Halving::default(),
            _marker: std::marker::PhantomData,
        }
    }

    halving_builder_methods!();

    /// Sample the pool and run successive halving over `splits`.
    pub fn fit<X, Y, S>(
        &self,
        x: &X,
        y: &Y,
        splits: &[Split],
        scorer: S,
    ) -> Result<HalvingSearchResult<E::Fitted, P>>
    where
        P: Clone + Send + Sync,
        X: SampleSet + Sync,
        Y: TargetSet + Sync,
        E: Fit<X, Y> + Send + Sync,
        E::Fitted: Predict<X, Output = Y>,
        S: Fn(&Y, &Y) -> Result<f64> + Sync,
    {
        let mut rng = ChaCha8Rng::seed_from_u64(self.halving.seed);
        let candidates = (0..self.n_candidates)
            .map(|_| (self.sampler)(&mut rng))
            .collect();
        self.halving
            .run(&self.factory, candidates, x, y, splits, &scorer)
    }
}
