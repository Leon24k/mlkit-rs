# Preprocessing

| Transformer | Notes |
|---|---|
| `StandardScaler`, `MinMaxScaler`, `RobustScaler` | numeric scaling; `inverse_transform` where meaningful |
| `SimpleImputer::{mean, median, constant}` | numeric `NaN` imputation |
| `CategoricalImputer::{most_frequent, constant}` | categorical null imputation |
| `OneHotEncoder` | `handle_unknown(HandleUnknown::Ignore)`, `drop_first` |
| `OrdinalEncoder` | `unknown_value` for unseen categories |
| `FunctionTransformer` | element-wise ops (`log1p`, `sqrt`, ...) |
| `VarianceThreshold`, `SelectKBest` | filter-style feature selection |
| `RFE` | wrapper-style feature selection (see [Feature Selection](feature-selection.md)) |

Each transformer follows the same shape:

```rust,ignore
let fitted = StandardScaler::new().fit(&x_train, &())?;
let x_scaled = fitted.transform(&x_test)?;
let one = fitted.transform_one(&[1.0, 2.0, 3.0][..])?;
```
