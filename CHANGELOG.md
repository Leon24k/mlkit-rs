# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Every sub-crate has its own README, keywords, and categories, so its crates.io
  page is no longer blank.
- The user guide is published at <https://leon24k.github.io/mlkit-rs/> and set as
  the crates' homepage.
- A tested example on the docs.rs front page; the README quick start now runs as
  a doctest.
- `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue and pull request
  templates, and Dependabot.

### Fixed
- The logo, demo GIF, and document links in the README were broken on crates.io;
  they are absolute URLs now.
- The guide's *Getting Started* chapter told readers to depend on `mlkit = "1"`,
  which is a different crate. It now shows the `mlkit-rs` package.
- `#[derive(ParamSpace)]` failed to compile on a struct with a field named `out`
  or `rng`. A field named `build` now gets a clear error instead of a duplicate
  definition error, and raw identifiers (`r#type`) are reported without the `r#`.

### Changed
- `mlkit-derive` builds against `syn` 3, the version `serde` and `thiserror`
  already use, so downstream builds compile one copy of `syn`.

## [1.0.1] - 2026-12-13

First release published to crates.io.

### Changed
- The umbrella crate is published as `mlkit-rs` (the `mlkit` name is taken on
  crates.io). The library name is still `mlkit`: depend on it with
  `mlkit = { package = "mlkit-rs", version = "1" }` and keep `use mlkit::prelude::*`.
- Tagging `vX.Y.Z` now tests, publishes every crate to crates.io, and creates the
  GitHub release (`.github/workflows/release.yml`).
- README rewritten with a logo and a demo GIF; crate descriptions refreshed; docs.rs
  shows the logo.

## [1.0.0] - 2026-12-08

First stable release. The public API is now covered by semantic versioning.

### Changed
- **Breaking:** `MlError`, `RegressionLoss`, `ClassificationCriterion`,
  `RegressionMetric`, `ClassificationMetric`, `ElementwiseOp`, `ImputeStrategy`,
  `CategoricalImputeStrategy`, `ScoreFunc`, and `HandleUnknown` are
  `#[non_exhaustive]`, so variants can be added in minor releases. Downstream
  `match`es on them need a wildcard arm.
- Stability chapter documents the 1.0 guarantees.

## [0.9.0] - 2026-12-08

### Added
- Property-based tests (`proptest`): scaler round-trips, splitter partitions,
  prediction shapes and probability rows, artifact round-trips.
- CI jobs: MSRV build on Rust 1.88, line-coverage gate (`cargo llvm-cov`, 75%),
  and `cargo semver-checks` against the latest release tag.
- Unit tests for `FunctionTransformer` and the `SampleSet` / `TargetSet` impls.

### Changed
- Workspace uses Cargo resolver 3 (MSRV-aware dependency resolution).
- `.cargo/config.toml` turns off the incremental cache and uses line-table debug
  info, which keeps `target/` small.

## [0.8.0] - 2026-12-07

### Added
- mdBook user guide in `book/` (getting started, data, preprocessing, pipelines,
  models, model selection, feature selection, serving, migrating from scikit-learn
  in a day, performance, stability). Code listings are `{{#include}}`d from
  examples that CI compiles and runs. CI builds the book.
- `examples/serving`: axum HTTP inference service (JSON rows → `predict_one` on a
  `ColumnTransformer` + histogram GBM pipeline, or a loaded artifact).
- `examples/wasm`: `wasm-bindgen` browser inference from a JSON artifact; CI builds
  it for `wasm32-unknown-unknown`.
- `model_selection_tour` example (halving search, nested CV, RFECV, permutation importance).

### Changed
- `Row::get_float` / `Row::get_categorical` treat a null of either kind as missing,
  so untyped JSON `null`s work for categorical and numeric columns alike.
- `faer` is used without default features (no `rayon`/`rand`/`npy`), and `rand`
  without default features: fewer dependencies, no `getrandom`, and the toolkit
  now builds for `wasm32-unknown-unknown`.

## [0.7.0] - 2026-12-07

### Added
- Criterion benchmark suite (`cargo bench -p mlkit --bench toolkit`): scaler, ridge,
  logistic, random forest, histogram GBM (regressor + classifier), 5-fold CV, and
  single-row / batch prediction latency.
- `benchmarks/sklearn_bench.py` running the same tasks in scikit-learn on a
  bit-identical `SplitMix64` dataset; results and methodology in `BENCHMARKS.md`.
- `sklearn_parity_on_benchmark_dataset` test: ridge coefficients equal scikit-learn
  within `1e-9`; histogram GBM held-out R² within 0.005 of scikit-learn.
- CI compiles the benchmarks (`cargo bench --no-run`).

### Changed
- Histogram GBM: split search is single-threaded below 64 features and node
  histograms below 2^19 cells, and gradients are gathered in node order. Fit on
  10 000 × 10 dropped from ~290 ms to ~125 ms (now 1.9x faster than scikit-learn).

## [0.6.0] - 2026-12-06

### Added
- `HalvingGridSearchCV` and `HalvingRandomSearchCV` (successive halving): candidates
  start on `min_resources` training rows per fold (default "exhaust": the final
  round uses all rows), the best `1 / factor` survive each round, and the budget
  grows by `factor`. Per-round results in `HalvingSearchResult::iterations`.
- `nested_cross_val_score`: outer folds in parallel, any inner tuning procedure
  via a closure returning a fitted model.

## [0.5.0] - 2026-12-06

### Added
- `FeatureImportances` trait in `mlkit-core` (`importance_scores()`), implemented by
  every tree, forest, and boosting model (impurity / gain) and by `RidgeRegression`
  and `LogisticRegression` (absolute coefficients).
- `RFE` / `FittedRFE` recursive feature elimination (`step`, `ranking()`,
  `selected_indices()`); the fitted selector transforms and also predicts with the
  estimator refitted on the surviving features.
- `RFECV`: elimination path evaluated per fold in parallel, best feature count
  chosen by mean CV score (ties prefer fewer features), then `RFE` refitted.
- `permutation_importance`: model-agnostic, parallel over features, seeded.

### Changed
- `mlkit-model-selection` now depends on `mlkit-preprocessing` (for `RFE`).

## [0.4.0] - 2026-12-06

### Added
- `HistGradientBoostingRegressor` / `HistGradientBoostingClassifier` (scikit-learn
  `HistGradientBoosting*` / `LightGBM` style):
  - quantile binning into `u8` codes (`max_bins` up to 255),
  - leaf-wise best-first growth bounded by `max_leaf_nodes` (+ optional `max_depth`),
  - histogram subtraction trick,
  - native missing-value routing (`NaN` bin, learned direction per split),
  - Newton leaf values with `l1_regularization` and `l2_regularization`,
  - rayon-parallel histogram building, split search, and batch prediction,
  - `SquaredError` / `Huber` regression, binary log-loss and multiclass softmax,
  - early stopping, gain-based feature importances, `predict_one`, serde.
  About 11x faster than the exact `GradientBoostingRegressor` on 50k x 10 data at equal fit.

## [0.3.0] - 2026-12-06

### Added
- `mlkit-adapters` feature `arrow`: `table_from_record_batch` / `table_to_record_batch`
  (numeric, boolean, `Utf8`, `LargeUtf8`, `Utf8View`, and string dictionary arrays).
- `mlkit-adapters` feature `polars`: `table_from_dataframe` / `table_to_dataframe`.
- `mlkit-adapters` feature `perpetual`: `PerpetualRegressor` and binary
  `PerpetualClassifier` wrapping the hyperparameter-free `perpetual` GBM.
  **Experimental**: every stable `perpetual` release requires nightly Rust, so this
  feature pins `perpetual = "=3.0.0-rc.2"` and is exempt from semver guarantees.
- Umbrella `mlkit` features `arrow`, `polars`, `perpetual`.

### Changed
- `mlkit-adapters` is pulled with `default-features = false` by the umbrella crate, so
  enabling one adapter no longer drags in `linfa`.

### Notes
- `forust-ml` adapter dropped from the roadmap: `perpetual` is its maintained successor.

## [0.2.0] - 2026-12-06

### Added
- New `mlkit-derive` crate with `#[derive(ParamSpace)]`: generates a typed
  `{Name}Grid` (cartesian product for `GridSearchCV`) and `{Name}Space`
  (sampler for `RandomizedSearchCV`) from a plain hyperparameter struct.
- `mlkit_model_selection::distributions`: `Distribution` trait plus `Choice`,
  `Uniform`, `LogUniform`, and `IntUniform`; closures implement `Distribution`.
- `SearchRng` alias and `derive` feature (default on) in `mlkit-model-selection`.

### Changed
- `gbm_tuning` example uses `#[derive(ParamSpace)]` instead of a hand-written sampler.

## [0.1.0] - 2026-12-06

### Added
- Initial release: core traits, `Table`/`Schema`/`Row`, versioned `Artifact`,
  preprocessing (scalers, imputers, encoders, feature selection), `Pipeline`,
  `NumericPipeline`, `ColumnTransformer`, splitters, metrics, `cross_val_score`,
  `GridSearchCV`, `RandomizedSearchCV`, pure-Rust linear models, CART,
  `RandomForest`, native gradient boosting, and the `linfa` adapter.

[Unreleased]: https://github.com/Leon24k/mlkit-rs/compare/v1.0.1...HEAD
[1.0.1]: https://github.com/Leon24k/mlkit-rs/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/Leon24k/mlkit-rs/compare/v0.9.0...v1.0.0
[0.9.0]: https://github.com/Leon24k/mlkit-rs/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/Leon24k/mlkit-rs/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/Leon24k/mlkit-rs/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/Leon24k/mlkit-rs/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/Leon24k/mlkit-rs/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Leon24k/mlkit-rs/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Leon24k/mlkit-rs/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Leon24k/mlkit-rs/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Leon24k/mlkit-rs/releases/tag/v0.1.0
