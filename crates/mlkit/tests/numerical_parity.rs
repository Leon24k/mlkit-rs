//! Numerical parity, edge-case, error-handling, and multi-adapter tests for `mlkit`.

use mlkit::prelude::*;
use ndarray::{Array1, Array2, array};

#[test]
fn artifact_rejects_unsupported_version() {
    let bad_json = br#"{
        "format_version": 999,
        "mlkit_version": "9.9.9",
        "metadata": {},
        "payload": [1.0, 2.0]
    }"#;
    let err = Artifact::<Vec<f64>>::from_json_bytes(bad_json).unwrap_err();
    assert!(matches!(
        err,
        MlError::UnsupportedArtifactVersion {
            found: 999,
            expected: 1
        }
    ));
}

#[test]
fn column_transformer_rejects_missing_and_mismatched_columns() {
    let train = Table::builder()
        .float_col("x", [1.0, 2.0, 3.0])
        .cat_col("c", ["a", "b", "a"])
        .build()
        .unwrap();

    let ct = ColumnTransformer::new()
        .numeric("num", ["x"], NumericPipeline::new().standard_scaler())
        .categorical_ordinal("cat", ["c"], None, OrdinalEncoder::new());

    let fitted = ct.fit(&train, &()).unwrap();

    // Missing column
    let bad_missing = Table::builder().float_col("x", [1.0]).build().unwrap();
    assert!(matches!(
        fitted.transform(&bad_missing),
        Err(MlError::SchemaMismatch(_))
    ));

    // Wrong dtype for column `c`
    let bad_dtype = Table::builder()
        .float_col("x", [1.0])
        .float_col("c", [42.0])
        .build()
        .unwrap();
    assert!(matches!(
        fitted.transform(&bad_dtype),
        Err(MlError::SchemaMismatch(_))
    ));
}

#[test]
fn logistic_regression_multiclass_and_probabilities_sum_to_one() {
    let mut x = Array2::<f64>::zeros((60, 2));
    let mut y = Array1::<usize>::zeros(60);
    for i in 0..60 {
        let cls = i % 3;
        let (cx, cy) = match cls {
            0 => (-4.0, -2.0),
            1 => (0.0, 4.0),
            _ => (4.0, -2.0),
        };
        x[(i, 0)] = cx + (i % 5) as f64 * 0.1;
        x[(i, 1)] = cy + (i % 4) as f64 * 0.1;
        y[i] = cls;
    }

    let fitted = LogisticRegression::new().c(5.0).fit(&x, &y).unwrap();
    let proba = fitted.predict_proba(&x).unwrap();
    assert_eq!(proba.dim(), (60, 3));
    for r in 0..60 {
        let sum: f64 = (0..3).map(|c| proba[(r, c)]).sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }
    let preds = fitted.predict(&x).unwrap();
    assert!(accuracy(&y, &preds).unwrap() > 0.98);
}

#[test]
fn gbm_regressor_huber_loss_and_early_stopping() {
    let n = 100;
    let mut x = Array2::<f64>::zeros((n, 2));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let v = -5.0 + 10.0 * (i as f64 / (n - 1) as f64);
        x[(i, 0)] = v;
        x[(i, 1)] = (i % 7) as f64 * 0.1;
        // Inject a strong outlier every 25 rows to test Huber robustness
        y[i] = if i % 25 == 0 { 50.0 } else { 2.0 * v + 1.0 };
    }

    let fitted = GradientBoostingRegressor::new()
        .n_estimators(120)
        .learning_rate(0.1)
        .max_depth(3)
        .loss(RegressionLoss::Huber { delta: 1.5 })
        .early_stopping(8, 0.2)
        .seed(42)
        .fit(&x, &y)
        .unwrap();

    assert!(fitted.n_estimators_fitted() >= 1);
    let pred_mid = fitted.predict_one(&[0.0, 0.2]).unwrap();
    assert!(
        (pred_mid - 1.0).abs() < 2.0,
        "Huber GBM should stay close to true line y=1 at x=0, got {pred_mid}"
    );
}

#[test]
fn cross_validate_returns_train_and_test_summaries() {
    let mut x = Array2::<f64>::zeros((20, 2));
    let mut y = Array1::<f64>::zeros(20);
    for i in 0..20 {
        let a = (i + 1) as f64;
        let b = ((i * 7) % 13) as f64;
        x[(i, 0)] = a;
        x[(i, 1)] = b;
        y[i] = 2.0 * a + 1.5 * b - 1.0;
    }
    let splits = KFold::new(5).shuffle(true).seed(42).split(20).unwrap();

    let pipe = Pipeline::new()
        .step(StandardScaler::new())
        .estimator(RidgeRegression::new().alpha(1e-4));

    let res = cross_validate(
        &pipe,
        &x,
        &y,
        &splits,
        |yt, yp| RegressionMetric::R2.score(yt, yp),
        true,
    )
    .unwrap();

    assert!(
        res.test_scores.mean > 0.999,
        "expected mean test R2 > 0.999, got {}",
        res.test_scores.mean
    );
    assert!(res.train_scores.unwrap().mean > 0.999);
}

#[test]
fn function_transformer_and_metrics_suite() {
    let x = array![[0.0, 4.0], [1.0, 9.0], [3.0, 16.0]];
    let (_, logged) = FunctionTransformer::new(ElementwiseOp::Log1p)
        .fit_transform(&x, &())
        .unwrap();
    assert!((logged[(0, 0)]).abs() < 1e-12);
    assert!((logged[(1, 0)] - 2.0_f64.ln()).abs() < 1e-12);

    let y_true = array![0usize, 0, 1, 1, 2, 2];
    let y_pred = array![0usize, 1, 1, 1, 2, 2];
    let (classes, cm) = confusion_matrix(&y_true, &y_pred).unwrap();
    assert_eq!(classes, vec![0, 1, 2]);
    assert_eq!(cm[(0, 0)], 1);
    assert_eq!(cm[(0, 1)], 1);
    assert!(f1_macro(&y_true, &y_pred).unwrap() > 0.8);
    assert!(f1_weighted(&y_true, &y_pred).unwrap() > 0.8);
}

#[cfg(feature = "linfa")]
#[test]
fn linfa_estimator_inside_mixed_table_gridsearch() {
    use linfa_trees::DecisionTree;

    let mut ages = Vec::new();
    let mut tiers = Vec::new();
    let mut y = Vec::new();
    for i in 0..48 {
        let high = i >= 24;
        ages.push(if high {
            40.0 + f64::from(i % 10)
        } else {
            20.0 + f64::from(i % 10)
        });
        tiers.push(if high { "pro" } else { "free" });
        y.push(usize::from(high));
    }

    let table = Table::builder()
        .float_col("age", ages)
        .cat_col("tier", tiers)
        .build()
        .unwrap();
    let y = Array1::from_vec(y);
    let splits = StratifiedKFold::new(4)
        .shuffle(true)
        .seed(42)
        .split(&y)
        .unwrap();

    let search = GridSearchCV::new(|&depth: &usize| {
        let ct = ColumnTransformer::new()
            .numeric("num", ["age"], NumericPipeline::new().standard_scaler())
            .categorical_onehot("cat", ["tier"], None, OneHotEncoder::new());
        Pipeline::new().step(ct).estimator(LinfaEstimator::new(
            DecisionTree::params().max_depth(Some(depth)),
        ))
    })
    .param_grid(vec![1, 2, 4])
    .refit(true);

    let res = search
        .fit(&table, &y, &splits, |yt, yp| {
            ClassificationMetric::Accuracy.score(yt, yp)
        })
        .unwrap();

    assert!((res.best_score - 1.0).abs() < 1e-12);
    let fitted = res.best_estimator.unwrap();
    let row = Row::new().with("age", 45.0).with("tier", "pro");
    assert_eq!(fitted.predict_one(&row).unwrap(), 1);
}
