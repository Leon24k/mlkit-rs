# Model Selection & Tuning

## Splitters and CV

`train_test_split`, `train_test_split_stratified`, `KFold`, `StratifiedKFold`,
`GroupKFold`, and `TimeSeriesSplit` produce `Vec<Split>` index sets.
`cross_val_score` / `cross_validate` evaluate folds in parallel; scorers are plain
functions such as `r2_score`, `accuracy`, or `ClassificationMetric::F1Binary.score`.

## Typed hyperparameters with `#[derive(ParamSpace)]`

```rust,ignore
#[derive(Debug, Clone, ParamSpace)]
struct Params { learning_rate: f64, max_leaf_nodes: usize }

let grid = Params::grid().learning_rate([0.05, 0.1]).max_leaf_nodes([15, 31]).build()?;
let sampler = Params::space()
    .learning_rate(LogUniform::new(1e-3, 0.3))
    .max_leaf_nodes(IntUniform::new(4, 64))
    .build()?;
```

## Searches

| Search | Use when |
|---|---|
| `GridSearchCV` | small explicit grids |
| `RandomizedSearchCV` | large or continuous spaces |
| `HalvingGridSearchCV` / `HalvingRandomSearchCV` | many candidates, expensive fits |
| `nested_cross_val_score` | you need an unbiased score of the tuning procedure itself |

All of them take a factory closure `|params| estimator`, so you can tune whole
pipelines (preprocessing included) without stringly-typed parameter names.

```rust,ignore
{{#include ../../crates/mlkit/examples/model_selection_tour.rs}}
```
