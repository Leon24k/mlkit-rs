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

/// Same `SplitMix64` dataset as `benches/toolkit.rs` and `benchmarks/sklearn_bench.py`.
fn splitmix_dataset() -> (Array2<f64>, Array1<f64>) {
    let unit = |k: u64| {
        let mut z = k.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let (n, d) = (10_000, 10);
    let x = Array2::from_shape_fn((n, d), |(i, j)| unit((i * d + j) as u64));
    let y = x
        .rows()
        .into_iter()
        .map(|r| {
            10.0 * (std::f64::consts::PI * r[0] * r[1]).sin()
                + 20.0 * (r[2] - 0.5).powi(2)
                + 10.0 * r[3]
                + 5.0 * r[4]
        })
        .collect();
    (x, y)
}

/// Reference values produced by scikit-learn 1.9 (`benchmarks/sklearn_bench.py` dataset).
#[test]
fn sklearn_parity_on_benchmark_dataset() {
    let (x, y) = splitmix_dataset();
    assert!(
        (x[(0, 0)] - SK_X00).abs() < 1e-15,
        "dataset generator drifted"
    );
    let cut = 8_000;
    let (tr, te): (Vec<usize>, Vec<usize>) = ((0..cut).collect(), (cut..x.nrows()).collect());
    let (x_tr, x_te) = (x.select_rows(&tr).unwrap(), x.select_rows(&te).unwrap());
    let (y_tr, y_te) = (
        y.select_indices(&tr).unwrap(),
        y.select_indices(&te).unwrap(),
    );

    let ridge = RidgeRegression::new().fit(&x_tr, &y_tr).unwrap();
    for (w, sk) in ridge.weights().iter().zip(SK_RIDGE_COEF) {
        assert!((w - sk).abs() < 1e-9, "ridge coef {w} vs sklearn {sk}");
    }
    assert!((ridge.intercept() - SK_RIDGE_INTERCEPT).abs() < 1e-9);

    let hist = HistGradientBoostingRegressor::new()
        .max_iter(100)
        .fit(&x_tr, &y_tr)
        .unwrap();
    let r2 = r2_score(&y_te, &hist.predict(&x_te).unwrap()).unwrap();
    // sklearn HistGradientBoostingRegressor(max_iter=100, early_stopping=False): 0.9906
    assert!(r2 > SK_HIST_R2 - 0.005, "hist r2 {r2}");
}

const SK_X00: f64 = 0.883_310_808_213_642_6;
const SK_RIDGE_COEF: [f64; 10] = [
    6.853_845_562_947_77,
    6.696_797_309_330_269,
    -0.020_634_878_113_525_545,
    9.909_625_363_554_772,
    5.006_105_973_241_711,
    -0.132_604_683_219_788_27,
    -0.078_837_066_697_177_27,
    0.012_546_898_493_425_447,
    0.120_646_415_665_514_3,
    0.104_564_634_538_063_3,
];
const SK_RIDGE_INTERCEPT: f64 = 0.153_951_977_178_655_5;
const SK_HIST_R2: f64 = 0.9906;
