# `mlkit-rs` — Pure-Rust Classical Machine Learning Toolkit

[![Rust 2024](https://img.shields.io/badge/rust-2024%20edition-orange.svg)](https://www.rust-lang.org/)
[![Unsafe Forbidden](https://img.shields.io/badge/unsafe-forbid-brightgreen.svg)](#design-principles)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

`mlkit-rs` is a modular, pure-Rust classical machine learning toolkit focused on closing the biggest workflow gaps when moving tabular ML pipelines from Python (`scikit-learn`) to production Rust:

- **Composable Pipelines (`mlkit-pipeline`)**: Compile-time typestate `Pipeline` + `FittedPipeline`, enum-backed `NumericPipeline`, and mixed-type **`ColumnTransformer`** (numeric + categorical columns in one pipeline).
- **Zero-Leakage Model Selection (`mlkit-model-selection`)**: `train_test_split`, `train_test_split_stratified`, `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`, parallel `cross_val_score`, `GridSearchCV`, `RandomizedSearchCV`, successive-halving `HalvingGridSearchCV` / `HalvingRandomSearchCV`, `nested_cross_val_score`, and full classification/regression metrics (`ROC-AUC`, `LogLoss`, `F1`, `R²`, `RMSE`, `MAE`, confusion matrix).
- **Rich Preprocessing (`mlkit-preprocessing`)**: `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `SimpleImputer`, `CategoricalImputer`, `OneHotEncoder`, `OrdinalEncoder`, `VarianceThreshold`, `SelectKBest`, `RFE`, `FunctionTransformer`; plus `RFECV` and model-agnostic `permutation_importance` in model selection.
- **Native Pure-Rust Estimators (`mlkit-ensemble`)**: Zero C/BLAS build dependencies! `faer`-backed `RidgeRegression` and `LogisticRegression`, CART `DecisionTreeRegressor`/`Classifier`, Rayon-parallel `RandomForestRegressor`/`Classifier`, and native **`GradientBoostingRegressor`/`Classifier`** (SquaredError, Huber, Binary Log-Loss, Multiclass Softmax, Newton leaf updates, early stopping), and LightGBM-style **`HistGradientBoostingRegressor`/`Classifier`** (binned, leaf-wise, native `NaN` handling, L1/L2 regularization, parallel split search).
- **Production Serving (`mlkit-core`)**: Single-record online inference (`predict_one(&Row)` / `predict_one(&[f64])`) with exact batch parity, schema validation, and versioned JSON/MessagePack `Artifact<T>` serialization.
- **Typed Hyperparameter Spaces (`mlkit-derive`)**: `#[derive(ParamSpace)]` turns a plain struct into a cartesian `Grid` builder and a `Space` sampler (`Choice`, `Uniform`, `LogUniform`, `IntUniform`) for `GridSearchCV` / `RandomizedSearchCV`.
- **Ecosystem Interop (`mlkit-adapters`)**: Optional features — `linfa` (run `linfa 0.9` estimators inside `Pipeline` / `GridSearchCV`), `arrow` (`RecordBatch` ⇄ `Table`), `polars` (`DataFrame` ⇄ `Table`), and experimental `perpetual` (hyperparameter-free GBM).

---

## Workspace Layout

```text
mlkit-rs/
├── crates/
│   ├── mlkit-core/            # Traits (Fit, Transform, Predict, PredictOne), Table/Row/Schema, Artifact I/O
│   ├── mlkit-preprocessing/   # Scalers, Imputers, OneHot/Ordinal Encoders, Feature Selection
│   ├── mlkit-pipeline/        # Fluent Pipeline, NumericPipeline, mixed-type ColumnTransformer
│   ├── mlkit-model-selection/ # Splitters, Metrics, cross_val_score, Grid/Randomized/Halving search, RFECV
│   ├── mlkit-ensemble/        # Pure-Rust Ridge/Logistic (faer), CART, RandomForest, GBDT, histogram GBDT
│   ├── mlkit-adapters/        # Optional linfa / Arrow / Polars / Perpetual adapters
│   └── mlkit/                 # Umbrella crate + prelude + end-to-end tests + examples
├── examples/
│   ├── serving/               # axum HTTP inference service
│   └── wasm/                  # browser inference via wasm-bindgen
├── book/                      # mdBook user guide (`mdbook serve book`)
└── docs/
    └── architecture.md        # Trait design, typestate patterns, and sklearn migration guide
```

---

## Quick Start

```rust
use mlkit::prelude::*;
use ndarray::Array1;

fn main() -> Result<()> {
    let csv = "\
age,income,city,tier,approved
24,4200,Jakarta,standard,0
31,8500,Jakarta,gold,1
NA,6200,Bandung,gold,1
45,3900,Surabaya,standard,0
29,9800,Jakarta,gold,1
52,4100,Bandung,standard,0
36,11200,Surabaya,gold,1
23,3500,,standard,0";

    let raw = Table::from_csv_str(csv)?;
    let (x, y_col) = raw.split_column("approved")?;
    let y = Array1::from_vec(
        y_col.as_float().unwrap().iter().map(|v| v.unwrap_or(0.0) as usize).collect()
    );

    // Build a mixed-type preprocessing + estimator pipeline
    let ct = ColumnTransformer::new()
        .numeric("num", ["age", "income"], NumericPipeline::new()
            .imputer(SimpleImputer::median())
            .standard_scaler())
        .categorical_onehot("cat", ["city", "tier"],
            Some(CategoricalImputer::most_frequent()),
            OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore));

    let pipe = Pipeline::new()
        .step(ct)
        .estimator(GradientBoostingClassifier::new().n_estimators(50).max_depth(3));

    // Train & persist as a single self-contained versioned MessagePack artifact
    let fitted = pipe.fit(&x, &y)?;
    let bytes = Artifact::new(fitted).to_msgpack_bytes()?;

    // Reload & serve a single record online with schema validation
    let loaded = Artifact::<
        FittedPipeline<FittedColumnTransformer, FittedGradientBoostingClassifier>,
    >::from_msgpack_bytes(&bytes)?
    .into_payload();
    let req = Row::new()
        .with("age", 34.0)
        .with("income", 9_600.0)
        .with("city", "Denpasar") // unseen category gracefully ignored
        .with("tier", "gold");
    let pred = loaded.predict_one(&req)?;
    println!("Prediction: {pred}");
    Ok(())
}
```

---

## User Guide

The full guide — including *Migrating from scikit-learn in a day* and production
serving (axum, WebAssembly) — lives in [`book/`](book/src/SUMMARY.md):

```bash
mdbook serve book   # http://localhost:3000
```

---

## Running Tests & Examples

```bash
# Run the full test suite (including Linfa adapter tests)
cargo test --workspace --all-features

# Run runnable end-to-end examples
cargo run -p mlkit --example tabular_pipeline
cargo run -p mlkit --example gbm_tuning

# Run Clippy & doc checks
cargo clippy --workspace --all-targets --all-features
cargo doc --workspace --all-features --no-deps
```

---

## Performance

On a 10 000 × 10 benchmark `mlkit-rs` beats scikit-learn 1.9 on most tasks (histogram GBM fit 1.9×, 5-fold CV 10×, single-row `predict_one` ≈270×); see [BENCHMARKS.md](BENCHMARKS.md) for the full table, methodology, and where scikit-learn still wins.

---

## Design Principles

1. **Compile-time Typestate Safety**: Unfitted configurations implement `Fit<&self>` and cannot call `.predict()`. Calling `.fit()` returns a distinct `Fitted*` type implementing `Predict` / `Transform` / `PredictOne`.
2. **Zero Data Leakage in CV**: `Fit::fit(&self, ...)` borrows `&self`, allowing `cross_val_score`, `GridSearchCV`, and `RandomizedSearchCV` to fit the entire preprocessing + model pipeline freshly inside each fold in parallel with `rayon`.
3. **Pure Rust (`#![forbid(unsafe_code)]`)**: Linear algebra runs on `faer` (no OpenBLAS/LAPACK/C toolchain required on Windows, macOS, or Linux).
4. **Train in Batch, Serve per Record**: Every built-in transformer and estimator implements both batch (`Transform`/`Predict`) and low-latency single-record (`TransformOne`/`PredictOne`) execution.

## License

Dual-licensed under either **MIT** or **Apache-2.0** at your option.
