<p align="center">
  <img src="https://raw.githubusercontent.com/Leon24k/mlkit-rs/main/assets/logo.svg" alt="mlkit-rs" width="380">
</p>

<p align="center">
  <strong>Classical machine learning for tabular data, in pure Rust.</strong>
</p>

<p align="center">
  <a href="https://github.com/Leon24k/mlkit-rs/actions/workflows/ci.yml"><img src="https://github.com/Leon24k/mlkit-rs/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://crates.io/crates/mlkit-rs"><img src="https://img.shields.io/crates/v/mlkit-rs.svg" alt="crates.io"></a>
  <a href="https://docs.rs/mlkit-rs"><img src="https://img.shields.io/docsrs/mlkit-rs" alt="docs.rs"></a>
  <a href="https://leon24k.github.io/mlkit-rs/"><img src="https://img.shields.io/badge/guide-mdBook-8A2BE2.svg" alt="User guide"></a>
  <a href="#stability"><img src="https://img.shields.io/badge/MSRV-1.88-orange.svg" alt="MSRV 1.88"></a>
  <a href="#design"><img src="https://img.shields.io/badge/unsafe-forbidden-brightgreen.svg" alt="unsafe forbidden"></a>
  <a href="#license"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg" alt="License: MIT OR Apache-2.0"></a>
</p>

A scikit-learn-style toolkit for classical machine learning on tabular data, written
in pure Rust. Train a preprocessing + model pipeline, tune it with cross-validation,
save it as one file, and serve single records in microseconds — with no Python, C,
or BLAS in the build.

- **Pipelines** that mix numeric and categorical columns (`ColumnTransformer`).
- **Models**: ridge, logistic regression, decision trees, random forest, gradient
  boosting, and LightGBM-style histogram gradient boosting.
- **Model selection**: splitters, metrics, cross-validation, grid / randomized /
  successive-halving search, nested CV, RFE, permutation importance.
- **Serving**: `predict_one` on a single row gives the same answer as batch
  prediction; fitted pipelines serialize to versioned JSON or MessagePack.
- **Runs anywhere Rust does**: Linux, macOS, Windows, and `wasm32-unknown-unknown`.

<p align="center">
  <img src="https://raw.githubusercontent.com/Leon24k/mlkit-rs/main/assets/demo.gif" alt="Defining a typed search space with derive(ParamSpace), then running the model_selection_tour and tabular_pipeline examples" width="820">
</p>

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [What's inside](#whats-inside)
- [Coming from scikit-learn](#coming-from-scikit-learn)
- [Examples](#examples)
- [Performance](#performance)
- [Design](#design)
- [Stability](#stability)
- [Development](#development)
- [Contributing](#contributing)
- [License](#license)

## Install

```toml
[dependencies]
mlkit = { package = "mlkit-rs", version = "1" }
ndarray = "0.16"
```

The package is `mlkit-rs` on crates.io (the `mlkit` name is taken); the `package`
key above lets you keep writing `use mlkit::prelude::*`.

Optional features, all off by default:

| Feature | Adds |
|---|---|
| `linfa` | Run `linfa 0.9` estimators inside `Pipeline` and `GridSearchCV` |
| `arrow` | `RecordBatch` ⇄ `Table` conversion |
| `polars` | `DataFrame` ⇄ `Table` conversion |
| `perpetual` | Hyperparameter-free GBM via `perpetual`. **Experimental**, outside the semver guarantee |

## Quick start

A mixed-type pipeline: impute and scale the numeric columns, one-hot encode the
categorical ones, fit gradient boosting, save it, load it, and score one request.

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

    // Preprocessing + estimator in one pipeline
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

    // Train, then persist as one self-contained versioned artifact
    let fitted = pipe.fit(&x, &y)?;
    let bytes = Artifact::new(fitted).to_msgpack_bytes()?;

    // Reload and serve a single record, with schema validation
    let loaded = Artifact::<
        FittedPipeline<FittedColumnTransformer, FittedGradientBoostingClassifier>,
    >::from_msgpack_bytes(&bytes)?
    .into_payload();
    let req = Row::new()
        .with("age", 34.0)
        .with("income", 9_600.0)
        .with("city", "Denpasar") // unseen category is ignored, not an error
        .with("tier", "gold");
    let pred = loaded.predict_one(&req)?;
    println!("Prediction: {pred}");
    Ok(())
}
```

Where to go next:

- **[User guide](https://leon24k.github.io/mlkit-rs/)**: every piece explained, including
  *Migrating from scikit-learn in a day*.
- **[API reference](https://docs.rs/mlkit-rs)** on docs.rs.
- **[Examples](https://github.com/Leon24k/mlkit-rs/tree/main/crates/mlkit/examples)**: runnable end-to-end programs.

## What's inside

`mlkit` is an umbrella crate; `use mlkit::prelude::*` brings in everything below.

| Crate | Contents |
|---|---|
| `mlkit-core` | Traits (`Fit`, `Transform`, `Predict`, `PredictProba`, `PredictOne`), `Table` / `Row` / `Schema`, versioned `Artifact` I/O |
| `mlkit-preprocessing` | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `SimpleImputer`, `CategoricalImputer`, `OneHotEncoder`, `OrdinalEncoder`, `FunctionTransformer`, `VarianceThreshold`, `SelectKBest`, `RFE` |
| `mlkit-pipeline` | `Pipeline`, `NumericPipeline`, `ColumnTransformer` |
| `mlkit-ensemble` | `RidgeRegression`, `LogisticRegression`, `DecisionTree*`, `RandomForest*`, `GradientBoosting*`, `HistGradientBoosting*` (regressor and classifier each) |
| `mlkit-model-selection` | `train_test_split`, `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`, metrics (ROC-AUC, log loss, F1, R², RMSE, MAE, confusion matrix), `cross_val_score`, `nested_cross_val_score`, `GridSearchCV`, `RandomizedSearchCV`, `HalvingGridSearchCV`, `HalvingRandomSearchCV`, `RFECV`, `permutation_importance` |
| `mlkit-derive` | `#[derive(ParamSpace)]`: typed hyperparameter grids and samplers (`Choice`, `Uniform`, `LogUniform`, `IntUniform`) |
| `mlkit-adapters` | Optional `linfa`, `arrow`, `polars`, `perpetual` interop |

Gradient boosting supports squared-error and Huber loss, binary and multiclass
classification, Newton leaf updates, and early stopping. The histogram variant adds
binned leaf-wise growth, native `NaN` handling, and L1/L2 regularization.

## Coming from scikit-learn

Most names carry over. The differences that matter:

| scikit-learn | mlkit-rs |
|---|---|
| `est.fit(X, y)` mutates `est` | `est.fit(&x, &y)?` returns a separate `Fitted*` value; only that one can predict |
| `pipe.predict(X)` | `fitted.predict(&x)?` for a batch, `fitted.predict_one(&row)?` for one record |
| `pandas.DataFrame` | `Table` (CSV, Arrow, or Polars in) |
| `joblib.dump` / `load` | `Artifact::new(fitted).to_msgpack_bytes()` / `from_msgpack_bytes` |
| `param_grid` dict | `#[derive(ParamSpace)]` struct, checked at compile time |
| `n_jobs=-1` | Parallel by default through `rayon` |
| Exceptions | `Result<T, MlError>` |

## Examples

```bash
cargo run -p mlkit-rs --example tabular_pipeline       # CSV → pipeline → artifact → predict_one
cargo run -p mlkit-rs --example gbm_tuning             # #[derive(ParamSpace)] + search
cargo run -p mlkit-rs --example model_selection_tour   # halving search, nested CV, RFECV, permutation importance
cargo run -p mlkit-serving-example                  # axum HTTP inference service
cargo build -p mlkit-wasm-example --target wasm32-unknown-unknown --release
```

## Performance

10 000 rows × 10 features, same bit-identical dataset on both sides, scikit-learn 1.9
with `n_jobs=-1` where available. Lower is better.

| Task | mlkit-rs | scikit-learn | Speedup |
|---|---:|---:|---:|
| `StandardScaler` fit + transform | 0.27 ms | 1.41 ms | 5.1× |
| `Ridge` fit | 0.63 ms | 1.00 ms | 1.6× |
| `LogisticRegression` fit | 10.1 ms | 7.1 ms | 0.70× |
| `RandomForestRegressor` fit (50 trees) | 211 ms | 286 ms | 1.4× |
| `HistGradientBoostingRegressor` fit (100 iter) | 125 ms | 236 ms | 1.9× |
| `cross_val_score(Ridge, 5-fold)` | 2.2 ms | 23.4 ms | 10.8× |
| Hist GBM `predict_one` (single row) | 3.5 µs | 960 µs | ≈270× |

scikit-learn still wins on logistic regression and on large histogram GBM fits
(about 1.5× faster at 200 000 × 20). Full table, hardware, and method are in
[BENCHMARKS.md](https://github.com/Leon24k/mlkit-rs/blob/main/BENCHMARKS.md).

## Design

1. **Unfitted and fitted are different types.** A configuration implements `Fit`;
   `.fit()` returns a `Fitted*` type that implements `Predict` / `Transform`. Calling
   `predict` on an unfitted model does not compile.
2. **No data leakage in cross-validation.** `fit` borrows `&self`, so every fold
   fits the whole preprocessing + model pipeline from scratch, in parallel.
3. **Pure Rust, `unsafe` forbidden.** Linear algebra runs on `faer`; no OpenBLAS,
   LAPACK, or C toolchain is needed on any platform.
4. **Train in batch, serve per record.** Every built-in transformer and estimator
   has both a batch path and a single-record path, tested to agree.

More detail in [docs/architecture.md](https://github.com/Leon24k/mlkit-rs/blob/main/docs/architecture.md).

## Stability

- [Semantic Versioning](https://semver.org) from 1.0: breaking API changes only in a
  new major version. CI runs `cargo semver-checks` on every push.
- Minimum supported Rust version is **1.88**; raising it is a minor-version change.
- Option and error enums are `#[non_exhaustive]`; match them with a wildcard arm.
- The `perpetual` feature is experimental and outside these guarantees.
- Releases are listed in [CHANGELOG.md](https://github.com/Leon24k/mlkit-rs/blob/main/CHANGELOG.md).

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo doc --workspace --no-deps
cargo bench -p mlkit-rs --bench toolkit
```

Add `--all-features` to cover the Arrow, Polars, and Perpetual adapters. That build
is large; CI runs it on Linux, macOS, and Windows, along with an MSRV build, a
WebAssembly build, a 75 % line-coverage gate, and the user guide.

## Contributing

Bug reports, feature requests, and pull requests are welcome. Start with
[CONTRIBUTING.md](https://github.com/Leon24k/mlkit-rs/blob/main/CONTRIBUTING.md); report security problems
privately as described in [SECURITY.md](https://github.com/Leon24k/mlkit-rs/blob/main/SECURITY.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/Leon24k/mlkit-rs/blob/main/LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](https://github.com/Leon24k/mlkit-rs/blob/main/LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option. This is the same dual license used by Rust itself and most of the
crate ecosystem: MIT for simplicity and GPLv2 compatibility, Apache-2.0 for its
explicit patent grant.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
