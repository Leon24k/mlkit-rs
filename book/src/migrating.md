# Migrating from scikit-learn

## Cheat sheet

| scikit-learn | mlkit-rs |
|---|---|
| `StandardScaler()` | `StandardScaler::new()` |
| `SimpleImputer(strategy="median")` | `SimpleImputer::median()` |
| `OneHotEncoder(handle_unknown="ignore")` | `OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore)` |
| `ColumnTransformer([...])` | `ColumnTransformer::new().numeric(..).categorical_onehot(..)` |
| `Pipeline([("prep", ct), ("model", m)])` | `Pipeline::new().step(ct).estimator(m)` |
| `train_test_split(X, y, stratify=y)` | `train_test_split_stratified(&x, &y, 0.2, seed)` |
| `StratifiedKFold(5, shuffle=True)` | `StratifiedKFold::new(5).shuffle(true).seed(seed)` |
| `cross_val_score(m, X, y, cv=cv)` | `cross_val_score(&m, &x, &y, &splits, scorer)` |
| `GridSearchCV(m, grid)` | `GridSearchCV::new(factory).param_grid(P::grid()...build()?)` |
| `RandomizedSearchCV(m, dists, n_iter=20)` | `RandomizedSearchCV::new(factory, P::space()...build()?, 20)` |
| `HalvingGridSearchCV(m, grid)` | `HalvingGridSearchCV::new(factory).param_grid(grid)` |
| `HistGradientBoostingClassifier()` | `HistGradientBoostingClassifier::new()` |
| `RFE(m, n_features_to_select=5)` | `RFE::new(m, 5)` |
| `permutation_importance(m, X, y)` | `permutation_importance(&m, &x, &y, scorer, n_repeats, seed)` |
| `joblib.dump(pipe, path)` | `Artifact::new(fitted).save_msgpack(path)` |
| `pipe.predict(X.iloc[[0]])` | `fitted.predict_one(&row)` |

## Porting a pipeline in a day

1. **Data** — load with `Table::from_csv_str` (or Arrow / Polars adapters); split the
   target off with `table.split_column("target")`.
2. **Preprocessing** — translate the `ColumnTransformer` column lists one-to-one.
3. **Model** — pick the same estimator; scikit-learn defaults are mirrored where
   names match (e.g. `HistGradientBoosting*`).
4. **Tuning** — turn the `param_grid` dict into a `#[derive(ParamSpace)]` struct and
   a factory closure; the compiler now checks every parameter name and type.
5. **Validate** — compare CV scores with the Python run on the same folds
   (export fold indices, or use `KFold` without shuffling on both sides).
6. **Ship** — `Artifact::save_msgpack`, then serve with `predict_one`
   (see [Serving](serving.md)).

## Differences to keep in mind

- Parameters are typed builder methods, not `set_params(**kwargs)`.
- Scorers are "greater is better" functions `Fn(&y_true, &y_pred) -> Result<f64>`.
- Random state is always an explicit `seed(u64)`; results are deterministic.
- Categorical columns stay strings until an encoder runs; there is no `pandas` dtype magic.
