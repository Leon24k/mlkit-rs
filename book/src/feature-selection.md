# Feature Selection & Inspection

| Tool | Kind | Needs |
|---|---|---|
| `VarianceThreshold` | filter | nothing |
| `SelectKBest` (`AnovaF`, `PearsonF`) | filter | target |
| `RFE` | wrapper | estimator whose fitted type implements `FeatureImportances` |
| `RFECV` | wrapper + CV | same, plus splits and a scorer |
| `permutation_importance` | model-agnostic inspection | any fitted `Predict` model |

`FeatureImportances` is implemented by every tree, forest, and boosting model
(impurity / gain) and by `RidgeRegression` / `LogisticRegression` (|coefficients|).
Implement it for your own estimator to use `RFE` with it.

A fitted `RFE` both transforms (keeps the selected columns) and predicts (with the
estimator refitted on those columns), so it can be the last step of a pipeline.
