# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

[0.2.0]: https://github.com/Leon24k/mlkit-rs/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Leon24k/mlkit-rs/releases/tag/v0.1.0
