# Serving in Production

## Artifacts

`Artifact<T>` wraps any serializable fitted model or pipeline with a format version,
the library version, and free-form metadata:

```rust,ignore
Artifact::new(fitted).with_meta("model", "churn-v3").save_msgpack("model.mlkit")?;
let model = Artifact::<MyFittedPipeline>::load_msgpack("model.mlkit")?.into_payload();
```

Loading an artifact written with an unsupported format version fails with
`MlError::UnsupportedArtifactVersion` instead of silently misbehaving.

## Single-row latency

`predict_one(&Row)` / `predict_one(&[f64])` skip batch allocation; a 100-tree
histogram GBM answers in a few microseconds.

## HTTP with axum

```rust,ignore
{{#include ../../examples/serving/src/main.rs}}
```

## In the browser with WebAssembly

The toolkit compiles for `wasm32-unknown-unknown` (CI builds it). Train natively,
export a JSON artifact, and load it in the browser:

```rust,ignore
{{#include ../../examples/wasm/src/lib.rs}}
```
