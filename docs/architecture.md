# `mlkit-rs` Architecture & `scikit-learn` Migration Guide

## 1. Core Architectural Decisions

### Compile-Time Typestate (`Fit` → `Fitted*`)
In Python's `scikit-learn`, calling `.predict()` on an unfitted model throws a runtime `NotFittedError`. In `mlkit-rs`, unfitted hyperparameter structs only implement `Fit<X, Y>`, while `fit(&self, x, y)` returns a distinct `Fitted*` struct implementing `Transform`, `Predict`, `PredictProba`, or `PredictOne`.

Crucially, `Fit::fit` borrows **`&self`** (never consuming `self`), so the same configuration or `EstimatorPipeline` can be cloned/shared across `rayon` threads during k-fold cross-validation and `GridSearchCV`.

### Static Pipelines + Enum-Backed Dynamic Steps
- **`Pipeline` / `EstimatorPipeline` / `FittedPipeline`** compose steps statically (`Chain<A, B>`, `SupervisedChain<A, B>`). This preserves exact intermediate types (for example, `Table -> Array2<f64> -> Array1<usize>`), incurs zero dynamic dispatch overhead during `predict_one`, and derives `serde::Serialize` / `Deserialize` automatically.
- **`NumericPipeline` / `NumericStep`** provide an enum-backed sequence of built-in numeric transformers so `GridSearchCV` can dynamically swap scalers/imputers at runtime while remaining 100% `serde`-serializable.

### Mixed-Type Tabular Data (`Table`, `Schema`, `Row`)
Homogeneous `Array2<f64>` cannot natively represent nullable strings alongside nullable floats. `mlkit-core` provides a lightweight column-oriented `Table` with explicit `Schema` validation:
- `Table` implements `SampleSet`, meaning `train_test_split`, `StratifiedKFold`, `cross_val_score`, and `GridSearchCV` split raw mixed-type tables directly—eliminating train/test preprocessing leakage.
- `FittedColumnTransformer` stores its required `Schema` and implements both `Transform<Table> -> Array2<f64>` and `TransformOne<Row> -> Vec<f64>`, guaranteeing exact parity between offline batch evaluation and online single-row serving.

### Pure-Rust Numerical Stack (`ndarray 0.16` + `faer`)
- `ndarray 0.16` is used across the workspace to guarantee zero-copy type compatibility with `linfa 0.9`.
- `faer` handles dense linear algebra (Cholesky LLT / QR fallback in `RidgeRegression` and damped Newton-IRLS in `LogisticRegression`), avoiding C/Fortran OpenBLAS build failures across platforms.

---

## 2. `scikit-learn` → `mlkit-rs` Cheat Sheet

| `scikit-learn` (Python) | `mlkit-rs` (Rust) |
| :--- | :--- |
| `StandardScaler()` / `MinMaxScaler()` / `RobustScaler()` | `StandardScaler::new()` / `MinMaxScaler::new()` / `RobustScaler::new()` |
| `SimpleImputer(strategy="median")` | `SimpleImputer::median()` |
| `OneHotEncoder(handle_unknown="ignore")` | `OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore)` |
| `OrdinalEncoder()` | `OrdinalEncoder::new()` |
| `VarianceThreshold()` / `SelectKBest(f_classif, k=5)` | `VarianceThreshold::new(0.0)` / `SelectKBest::new(5, ScoreFunc::AnovaF)` |
| `ColumnTransformer([...])` | `ColumnTransformer::new().numeric(...).categorical_onehot(...)` |
| `Pipeline([("prep", ct), ("clf", clf)])` | `Pipeline::new().step(ct).estimator(clf)` |
| `train_test_split(X, y, stratify=y)` | `train_test_split_stratified(&x, &y, 0.2, 42)` |
| `StratifiedKFold(n_splits=5, shuffle=True)` | `StratifiedKFold::new(5).shuffle(true).seed(42)` |
| `cross_val_score(pipe, X, y, cv=cv)` | `cross_val_score(&pipe, &x, &y, &splits, scorer)` |
| `GridSearchCV(pipe, param_grid, cv=cv)` | `GridSearchCV::new(\|p\| ...).param_grid(grid).fit(&x, &y, &splits, scorer)` |
| `RandomizedSearchCV(pipe, dist, n_iter=20)` | `RandomizedSearchCV::new(\|p\| ..., \|rng\| ..., 20).fit(...)` |
| `GradientBoostingClassifier()` | `GradientBoostingClassifier::new()` |
| `joblib.dump(pipe, "model.joblib")` | `Artifact::new(fitted).save_msgpack("model.mlkit")` |
