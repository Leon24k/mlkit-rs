# Pipelines & `ColumnTransformer`

- **`Pipeline::new().step(a).then(b).estimator(model)`** — a statically typed chain;
  fitting returns `FittedPipeline`, which implements `Predict`, `PredictProba`, and
  `PredictOne` whenever the final estimator does. Zero dynamic dispatch.
- **`NumericPipeline`** — an enum-backed list of numeric steps
  (`.imputer(..)`, `.standard_scaler()`, ...) that can be chosen at runtime, e.g.
  inside a hyperparameter search.
- **`ColumnTransformer`** — routes named `Table` columns to numeric or categorical
  sub-pipelines and concatenates the results:

```rust,ignore
let ct = ColumnTransformer::new()
    .numeric("num", ["age", "income"],
        NumericPipeline::new().imputer(SimpleImputer::median()).standard_scaler())
    .categorical_onehot("cat", ["city"],
        Some(CategoricalImputer::most_frequent()),
        OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore))
    .remainder(Remainder::Drop);
```

A fitted `ColumnTransformer` stores the schema it was trained on and validates every
incoming `Table` or `Row` against it.
