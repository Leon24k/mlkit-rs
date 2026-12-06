//! End-to-end integration tests exercising the full `mlkit` workflow:
//! mixed-type `Table` -> `ColumnTransformer` -> `Pipeline` -> `GridSearchCV`/`RandomizedSearchCV`
//! -> `Artifact` JSON & `MessagePack` persistence -> batch vs single-row `predict_one` parity.

use mlkit::prelude::*;
use ndarray::{Array1, Array2};
use rand::Rng;

fn synthetic_credit_table(n: usize) -> (Table, Array1<usize>) {
    let mut ages = Vec::with_capacity(n);
    let mut incomes = Vec::with_capacity(n);
    let mut cities = Vec::with_capacity(n);
    let mut tiers = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);

    for i in 0..n {
        let city = match i % 3 {
            0 => "Jakarta",
            1 => "Bandung",
            _ => "Surabaya",
        };
        let tier = if i % 2 == 0 { "gold" } else { "standard" };
        let age = 22.0 + (i % 40) as f64;
        let income = 3000.0 + (i % 15) as f64 * 1200.0;

        // Clear deterministic signal with missing values injected periodically
        let score = (income / 1000.0) * 0.4
            + if tier == "gold" { 2.5 } else { -1.5 }
            + if city == "Jakarta" { 1.0 } else { 0.0 }
            - (age - 35.0).abs() * 0.05;
        let label = usize::from(score > 4.5);

        ages.push(if i % 11 == 0 { None } else { Some(age) });
        incomes.push(if i % 13 == 0 { None } else { Some(income) });
        cities.push(if i % 17 == 0 {
            None
        } else {
            Some(city.to_owned())
        });
        tiers.push(Some(tier.to_owned()));
        y.push(label);
    }

    let table = Table::builder()
        .opt_float_col("age", ages)
        .opt_float_col("income", incomes)
        .opt_cat_col("city", cities)
        .opt_cat_col("tier", tiers)
        .build()
        .unwrap();

    (table, Array1::from_vec(y))
}

#[derive(Debug, Clone)]
struct SearchParams {
    use_robust: bool,
    c: f64,
}

#[derive(Debug, Clone)]
struct GbmParams {
    n_estimators: usize,
    learning_rate: f64,
    max_depth: usize,
}

#[test]
fn end_to_end_mixed_table_pipeline_gridsearch_artifact_and_predict_one() {
    let (table, y) = synthetic_credit_table(120);
    let split = train_test_split_stratified(&table, &y, 0.25, 42).unwrap();

    let cv_splits = StratifiedKFold::new(4)
        .shuffle(true)
        .seed(42)
        .split(&split.y_train)
        .unwrap();

    // Tune BOTH scaler type (via NumericStep!) and LogisticRegression C in one GridSearchCV
    let grid: Vec<SearchParams> = cartesian2(&[false, true], &[0.1, 1.0, 10.0])
        .into_iter()
        .map(|(use_robust, c)| SearchParams { use_robust, c })
        .collect();

    let search = GridSearchCV::new(|p: &SearchParams| {
        let num_pipe = if p.use_robust {
            NumericPipeline::new()
                .imputer(SimpleImputer::median())
                .robust_scaler()
        } else {
            NumericPipeline::new()
                .imputer(SimpleImputer::mean())
                .standard_scaler()
        };

        let ct = ColumnTransformer::new()
            .numeric("num", ["age", "income"], num_pipe)
            .categorical_onehot(
                "cat",
                ["city", "tier"],
                Some(CategoricalImputer::most_frequent()),
                OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore),
            );

        Pipeline::new()
            .step(ct)
            .estimator(LogisticRegression::new().c(p.c))
    })
    .param_grid(grid)
    .refit(true);

    let result = search
        .fit(&split.x_train, &split.y_train, &cv_splits, |yt, yp| {
            ClassificationMetric::F1Binary.score(yt, yp)
        })
        .unwrap();

    assert!(
        result.best_score > 0.80,
        "expected strong CV F1, got {}",
        result.best_score
    );
    let best_model = result.best_estimator.expect("refit enabled");

    // Test batch accuracy & ROC-AUC on held-out test set
    let test_preds = best_model.predict(&split.x_test).unwrap();
    let test_proba = best_model.predict_proba(&split.x_test).unwrap();
    let pos_scores = test_proba.column(1).to_owned();
    let test_acc = accuracy(&split.y_test, &test_preds).unwrap();
    let test_auc = roc_auc_score(&split.y_test, &pos_scores).unwrap();
    assert!(
        test_acc > 0.80,
        "expected test accuracy > 0.80, got {test_acc}"
    );
    assert!(
        test_auc > 0.85,
        "expected test ROC-AUC > 0.85, got {test_auc}"
    );

    // Persist entire fitted mixed-type pipeline into a versioned MessagePack Artifact and reload!
    let artifact = Artifact::new(best_model)
        .with_meta("dataset", "synthetic_credit")
        .with_meta("cv_f1", format!("{:.4}", result.best_score));
    let bytes = artifact.to_msgpack_bytes().unwrap();
    let restored: Artifact<FittedPipeline<FittedColumnTransformer, FittedLogisticRegression>> =
        Artifact::from_msgpack_bytes(&bytes).unwrap();
    assert_eq!(restored.metadata["dataset"], "synthetic_credit");
    let loaded_pipe = restored.into_payload();

    // Verify exact parity between restored batch predict(&Table) and single-row predict_one(&Row)
    let reloaded_preds = loaded_pipe.predict(&split.x_test).unwrap();
    assert_eq!(reloaded_preds, test_preds);
    for r in 0..split.x_test.n_rows() {
        let row = split.x_test.row(r).unwrap();
        let single_pred = loaded_pipe.predict_one(&row).unwrap();
        assert_eq!(single_pred, reloaded_preds[r]);
    }

    // Verify unseen category at serving time is gracefully handled (HandleUnknown::Ignore)
    let unseen_row = Row::new()
        .with("age", 30.0)
        .with("income", 15_000.0)
        .with("city", "Denpasar")
        .with("tier", "gold");
    let pred = loaded_pipe.predict_one(&unseen_row).unwrap();
    assert!(pred <= 1);
}

#[test]
fn end_to_end_gbm_randomized_search_and_supervised_feature_selection() {
    // 5 features: f0 & f1 informative, f2..f4 noise
    let n = 100;
    let mut x = Array2::<f64>::zeros((n, 5));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let a = 6.0 * (i as f64 / (n - 1) as f64);
        let b = ((i * 17) % 100) as f64 / 25.0 - 2.0;
        x[(i, 0)] = a;
        x[(i, 1)] = b;
        x[(i, 2)] = ((i * 31) % 29) as f64 * 0.05;
        x[(i, 3)] = ((i * 13) % 23) as f64 * 0.05;
        x[(i, 4)] = 1.0; // constant feature
        y[i] = 0.5 * a * a + 2.0 * a - 2.5 * b;
    }

    let split = train_test_split(&x, &y, 0.2, Some(7), true).unwrap();
    let folds = KFold::new(3)
        .shuffle(true)
        .seed(7)
        .split(split.x_train.nrows())
        .unwrap();

    let search = RandomizedSearchCV::new(
        |p: &GbmParams| {
            Pipeline::new()
                .step(VarianceThreshold::new(0.0))
                .then_supervised(SelectKBest::new(2, ScoreFunc::PearsonF))
                .estimator(
                    GradientBoostingRegressor::new()
                        .n_estimators(p.n_estimators)
                        .learning_rate(p.learning_rate)
                        .max_depth(p.max_depth)
                        .seed(42),
                )
        },
        |rng| {
            let n_est = [25, 40, 60][(rng.next_u64() as usize) % 3];
            let lr = [0.08, 0.12, 0.18][(rng.next_u64() as usize) % 3];
            let depth = [2, 3, 4][(rng.next_u64() as usize) % 3];
            GbmParams {
                n_estimators: n_est,
                learning_rate: lr,
                max_depth: depth,
            }
        },
        6,
    )
    .seed(123)
    .refit(true);

    let res = search
        .fit(&split.x_train, &split.y_train, &folds, |yt, yp| {
            RegressionMetric::R2.score(yt, yp)
        })
        .unwrap();

    assert!(
        res.best_score > 0.85,
        "expected R2 > 0.85, got {}",
        res.best_score
    );
    let fitted = res.best_estimator.unwrap();
    let test_preds = fitted.predict(&split.x_test).unwrap();
    let test_r2 = r2_score(&split.y_test, &test_preds).unwrap();
    assert!(test_r2 > 0.85, "expected held-out R2 > 0.85, got {test_r2}");

    // Single-row online prediction parity
    let row0 = split.x_test.row(0).to_vec();
    let single = fitted.predict_one(row0.as_slice()).unwrap();
    assert!((single - test_preds[0]).abs() < 1e-12);
}

#[test]
fn random_forest_classifier_serde_and_predict_one() {
    let mut x = Array2::<f64>::zeros((60, 3));
    let mut y = Array1::<usize>::zeros(60);
    for i in 0..60 {
        let cls = i % 2;
        x[(i, 0)] = if cls == 1 { 3.0 } else { -3.0 } + (i % 5) as f64 * 0.2;
        x[(i, 1)] = if cls == 1 { 2.0 } else { -2.0 } - (i % 4) as f64 * 0.1;
        x[(i, 2)] = (i % 7) as f64;
        y[i] = cls;
    }

    let rf = RandomForestClassifier::new()
        .n_estimators(25)
        .max_depth(4)
        .seed(99);
    let fitted = rf.fit(&x, &y).unwrap();
    let json = serde_json::to_string(&fitted).unwrap();
    let restored: mlkit::ensemble::FittedRandomForestClassifier =
        serde_json::from_str(&json).unwrap();

    assert_eq!(restored.predict(&x).unwrap(), y);
    assert_eq!(restored.predict_one(&[3.1, 2.0, 1.0]).unwrap(), 1);
    assert_eq!(restored.predict_one(&[-3.1, -2.0, 1.0]).unwrap(), 0);
}
