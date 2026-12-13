# Getting Started

```toml
[dependencies]
mlkit = { package = "mlkit-rs", version = "1" }
ndarray = "0.16"
# optional integrations:
# mlkit = { package = "mlkit-rs", version = "1", features = ["arrow", "polars", "linfa"] }
```

Everything you normally need is in the prelude:

```rust,ignore
use mlkit::prelude::*;
```

## A complete workflow

CSV → mixed-type `Table` → `ColumnTransformer` → `Pipeline` → `GridSearchCV` →
versioned artifact → single-row prediction:

```rust,ignore
{{#include ../../crates/mlkit/examples/tabular_pipeline.rs}}
```

Run it with `cargo run -p mlkit-rs --example tabular_pipeline`.

## The three traits to know

| Trait | Implemented by | Gives you |
|---|---|---|
| `Fit<X, Y>` | unfitted configs | `fit(&self, &x, &y) -> Fitted` |
| `Transform<X>` / `TransformOne<R>` | fitted transformers | batch / single-row transform |
| `Predict<X>` / `PredictProba<X>` / `PredictOne<R>` | fitted estimators | batch / probability / single-row prediction |
