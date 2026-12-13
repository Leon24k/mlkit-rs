# mlkit-preprocessing

Scalers, imputers, one-hot and ordinal encoders, `FunctionTransformer`, and feature selectors (`VarianceThreshold`, `SelectKBest`, `RFE`).

Part of [mlkit-rs](https://github.com/Leon24k/mlkit-rs), a scikit-learn-style toolkit for classical machine
learning on tabular data in pure Rust.

**Most users should depend on the umbrella crate instead**, which re-exports this crate as `mlkit::preprocessing`:

```toml
[dependencies]
mlkit = { package = "mlkit-rs", version = "1" }
```

- [User guide](https://leon24k.github.io/mlkit-rs/)
- [API reference](https://docs.rs/mlkit-preprocessing)
- [Changelog](https://github.com/Leon24k/mlkit-rs/blob/main/CHANGELOG.md)

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/Leon24k/mlkit-rs/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/Leon24k/mlkit-rs/blob/main/LICENSE-MIT) at your option.
