# Models

| Model | Type | Highlights |
|---|---|---|
| `RidgeRegression` | regression | Cholesky / QR via `faer`; matches scikit-learn to `1e-9` |
| `LogisticRegression` | classification | Newton/IRLS, binary + one-vs-rest |
| `DecisionTreeRegressor` / `Classifier` | both | CART, gini / entropy |
| `RandomForestRegressor` / `Classifier` | both | parallel trees, bootstrap, `MaxFeatures` |
| `GradientBoostingRegressor` / `Classifier` | both | exact-split GBDT, Huber, softmax, early stopping |
| `HistGradientBoostingRegressor` / `Classifier` | both | binned, leaf-wise, native `NaN`, L1/L2, parallel |

## Histogram gradient boosting

The default choice for tabular data. Mirrors scikit-learn's
`HistGradientBoosting*` defaults (`max_iter = 100`, `learning_rate = 0.1`,
`max_leaf_nodes = 31`, `min_samples_leaf = 20`, `max_bins = 255`):

```rust,ignore
let model = HistGradientBoostingClassifier::new()
    .max_iter(300)
    .learning_rate(0.05)
    .l2_regularization(1.0)
    .early_stopping(10, 0.1)
    .fit(&x, &y)?;               // NaN in x is fine: each split learns where missing goes
let proba = model.predict_proba(&x_new)?;
```

## External models

- `linfa` estimators: wrap with `LinfaEstimator::new(params)` (feature `linfa`).
- `perpetual` hyperparameter-free GBM: `PerpetualRegressor` / `PerpetualClassifier`
  (feature `perpetual`, **experimental** — it tracks a pre-release crate).

Any type implementing `Fit` + `Predict` works everywhere in the toolkit.
