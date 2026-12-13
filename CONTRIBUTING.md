# Contributing to mlkit-rs

Thanks for helping. Bug reports, documentation fixes, new estimators, and
performance work are all welcome.

## Before you start

- **Bug or small fix:** open a pull request directly.
- **New feature or API change:** open an issue first so the design can be agreed
  before you write code. The public API is frozen under semantic versioning, so
  additions need a little care.
- **Security problem:** do not open a public issue. See [SECURITY.md](SECURITY.md).

## Setup

You need Rust 1.88 or newer (`rustup update stable`). No C compiler, BLAS, or
Python is required.

```bash
git clone https://github.com/Leon24k/mlkit-rs
cd mlkit-rs
cargo test --workspace
```

## Checks CI runs

Run these before pushing; CI fails on any warning.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo doc --workspace --no-deps
```

Add `--all-features` to include the Arrow, Polars, and Perpetual adapters. That
build is large, so it is fine to leave it to CI unless you touched
`crates/mlkit-adapters`.

CI also checks the minimum supported Rust version (1.88), a WebAssembly build,
75 % line coverage, and `cargo semver-checks` against the last release.

## Guidelines

- **No `unsafe`.** The workspace forbids it.
- **No C or BLAS dependencies.** Pure Rust only, so the crate builds everywhere
  including `wasm32-unknown-unknown`.
- **Keep the typestate pattern.** A configuration type implements `Fit` and
  returns a separate `Fitted*` type that implements `Predict` / `Transform`.
- **Batch and single-record paths must agree.** A new transformer or estimator
  needs both, plus a test that they give the same answer.
- **Test against a reference.** Where scikit-learn has the same algorithm, compare
  against its output in a test.
- **No breaking changes** outside a major release. Mark new option and error
  enums `#[non_exhaustive]`.
- **Document public items.** `missing_docs` is a warning and CI denies warnings.
- Add a line to the `Unreleased` section of [CHANGELOG.md](CHANGELOG.md) for
  anything a user would notice.

## Repository layout

| Path | Contents |
|---|---|
| `crates/mlkit` | Umbrella crate (`mlkit-rs` on crates.io), examples, benches, integration tests |
| `crates/mlkit-core` | Traits, `Table`, errors, artifacts |
| `crates/mlkit-preprocessing` | Scalers, imputers, encoders, selectors |
| `crates/mlkit-pipeline` | `Pipeline`, `ColumnTransformer` |
| `crates/mlkit-ensemble` | Linear models, trees, forests, gradient boosting |
| `crates/mlkit-model-selection` | Splitters, metrics, CV, search |
| `crates/mlkit-derive` | `#[derive(ParamSpace)]` |
| `crates/mlkit-adapters` | Optional linfa / Arrow / Polars / Perpetual interop |
| `book/` | User guide (mdBook), published to <https://leon24k.github.io/mlkit-rs/> |
| `docs/architecture.md` | Design notes |

## License

By contributing you agree that your work is dual licensed under MIT and
Apache-2.0, as described in the [README](README.md#license).
