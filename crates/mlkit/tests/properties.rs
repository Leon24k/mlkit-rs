//! Property-based tests (proptest): invariants that must hold for any input.

use mlkit::prelude::*;
use ndarray::{Array1, Array2};
use proptest::prelude::*;

/// Matrices with 2..40 rows, 1..5 columns, finite values in [-1e3, 1e3].
fn matrix() -> impl Strategy<Value = Array2<f64>> {
    (2usize..40, 1usize..5).prop_flat_map(|(r, c)| {
        prop::collection::vec(-1e3f64..1e3, r * c)
            .prop_map(move |v| Array2::from_shape_vec((r, c), v).unwrap())
    })
}

fn assert_partition(splits: &[Split], n: usize) {
    let mut seen_test = vec![0usize; n];
    for s in splits {
        let mut all: Vec<usize> = s.train.iter().chain(&s.test).copied().collect();
        all.sort_unstable();
        all.dedup();
        assert_eq!(
            all.len(),
            s.train.len() + s.test.len(),
            "train/test overlap"
        );
        for &i in &s.test {
            seen_test[i] += 1;
        }
    }
    assert!(
        seen_test.iter().all(|&c| c == 1),
        "each row must be tested exactly once"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn standard_scaler_roundtrips(x in matrix()) {
        let fitted = StandardScaler::new().fit(&x, &()).unwrap();
        let back = fitted.inverse_transform(&fitted.transform(&x).unwrap()).unwrap();
        for (a, b) in x.iter().zip(back.iter()) {
            prop_assert!((a - b).abs() <= 1e-9 * (1.0 + a.abs()));
        }
    }

    #[test]
    fn minmax_scaler_maps_training_data_into_unit_interval(x in matrix()) {
        let out = MinMaxScaler::new().fit_transform(&x, &()).unwrap().1;
        prop_assert!(out.iter().all(|v| (-1e-12..=1.0 + 1e-12).contains(v)));
    }

    #[test]
    fn kfold_partitions_rows(n in 4usize..200, k in 2usize..5, seed: u64) {
        let splits = KFold::new(k).shuffle(true).seed(seed).split(n).unwrap();
        prop_assert_eq!(splits.len(), k);
        assert_partition(&splits, n);
    }

    #[test]
    fn stratified_kfold_partitions_rows(labels in prop::collection::vec(0usize..3, 30..120), seed: u64) {
        let y = Array1::from_vec(labels);
        // Every class needs at least n_splits members.
        prop_assume!((0..3).all(|c| y.iter().filter(|&&v| v == c).count() >= 3));
        let splits = StratifiedKFold::new(3).shuffle(true).seed(seed).split(&y).unwrap();
        assert_partition(&splits, y.len());
    }

    #[test]
    fn metrics_stay_in_range(
        pairs in prop::collection::vec((0usize..2, 0.0f64..1.0), 2..100)
    ) {
        let y = Array1::from_vec(pairs.iter().map(|p| p.0).collect());
        let p = Array1::from_vec(pairs.iter().map(|p| p.1).collect());
        let pred = p.mapv(|v| usize::from(v > 0.5));
        let acc = accuracy(&y, &pred).unwrap();
        prop_assert!((0.0..=1.0).contains(&acc));
        prop_assert!(log_loss(&y, &p).unwrap() >= 0.0);
        if y.iter().any(|&v| v == 0) && y.iter().any(|&v| v == 1) {
            let auc = roc_auc_score(&y, &p).unwrap();
            prop_assert!((0.0..=1.0).contains(&auc));
        }
    }

    #[test]
    fn r2_of_perfect_prediction_is_one(y in prop::collection::vec(-1e3f64..1e3, 2..50)) {
        let y = Array1::from_vec(y);
        prop_assume!(y.iter().any(|&v| (v - y[0]).abs() > 1e-6));
        prop_assert!((r2_score(&y, &y).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn hist_gbm_predict_one_matches_batch_with_missing(
        x in matrix(),
        nan_mask in prop::collection::vec(any::<bool>(), 200),
    ) {
        let mut x = x;
        let n = x.len();
        for (v, &m) in x.iter_mut().zip(nan_mask.iter().cycle()).take(n) {
            if m { *v = f64::NAN; }
        }
        let y: Array1<f64> = (0..x.nrows()).map(|i| (i % 3) as f64).collect();
        let model = HistGradientBoostingRegressor::new()
            .max_iter(5)
            .min_samples_leaf(1)
            .fit(&x, &y)
            .unwrap();
        let batch = model.predict(&x).unwrap();
        for (r, row) in x.rows().into_iter().enumerate() {
            let one = model.predict_one(&row.to_vec()).unwrap();
            prop_assert!((one - batch[r]).abs() < 1e-12 && one.is_finite());
        }
    }

    #[test]
    fn one_hot_rows_sum_to_one_or_zero(cats in prop::collection::vec(0u8..4, 3..30)) {
        let names: Vec<String> = cats.iter().map(|c| format!("c{c}")).collect();
        let table = Table::builder().cat_col("k", names.clone()).build().unwrap();
        let ct = ColumnTransformer::new().categorical_onehot(
            "cat", ["k"], None, OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore));
        let fitted = ct.fit(&table, &()).unwrap();
        let out = fitted.transform(&table).unwrap();
        for row in out.rows() {
            prop_assert!((row.sum() - 1.0).abs() < 1e-12);
        }
        let unseen = Row::new().with("k", "zzz");
        prop_assert!(fitted.transform_one(&unseen).unwrap().iter().all(|&v| v == 0.0));
    }
}
