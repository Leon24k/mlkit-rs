# Introduction

`mlkit-rs` is a pure-Rust classical machine-learning toolkit for tabular data. It
brings the scikit-learn workflow — preprocessing, pipelines, cross-validation,
hyperparameter search, gradient boosting — to Rust, with:

- **Compile-time typestate**: an unfitted model cannot `predict`; `fit` returns a
  distinct `Fitted*` type.
- **Leak-free model selection**: `fit(&self, ..)` borrows, so the whole pipeline is
  refitted inside every CV fold, in parallel with `rayon`.
- **No C toolchain**: linear algebra on `faer`; `#![forbid(unsafe_code)]` across the workspace.
- **Train in batch, serve per row**: every transformer and estimator also has a
  single-record `transform_one` / `predict_one` path with exact batch parity.

| Crate | Purpose |
|---|---|
| `mlkit-rs` | Umbrella crate and `prelude` — depend on this one (imported as `mlkit`) |
| `mlkit-core` | Traits, `Table` / `Row` / `Schema`, `Artifact`, errors |
| `mlkit-preprocessing` | Scalers, imputers, encoders, feature selection, `RFE` |
| `mlkit-pipeline` | `Pipeline`, `NumericPipeline`, `ColumnTransformer` |
| `mlkit-model-selection` | Splitters, metrics, CV, grid / random / halving search, inspection |
| `mlkit-ensemble` | Linear models, CART, random forests, gradient boosting |
| `mlkit-derive` | `#[derive(ParamSpace)]` |
| `mlkit-adapters` | `linfa`, Arrow, Polars, `perpetual` interop (feature-gated) |

Every code listing in this guide is included from a file that CI compiles and runs.
