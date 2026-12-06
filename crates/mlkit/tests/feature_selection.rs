//! RFE, RFECV, and permutation importance on data with 3 informative + 5 noise features.

use mlkit::prelude::*;
use ndarray::{Array1, Array2};

fn data() -> (Array2<f64>, Array1<f64>) {
    let n = 300;
    let x = Array2::from_shape_fn((n, 8), |(i, j)| {
        ((i * (2 * j + 3) * 7919 + j * 31) % 1009) as f64 / 1009.0 - 0.5
    });
    let y = x
        .rows()
        .into_iter()
        .map(|r| 4.0 * r[1] - 3.0 * r[4] + 2.0 * r[6])
        .collect();
    (x, y)
}

#[test]
fn rfe_keeps_informative_features_and_predicts() {
    let (x, y) = data();
    let rfe = RFE::new(RidgeRegression::new(), 3)
        .step(2)
        .fit(&x, &y)
        .unwrap();
    assert_eq!(rfe.selected_indices(), &[1, 4, 6]);
    assert_eq!(rfe.ranking().iter().filter(|&&r| r == 1).count(), 3);
    assert!(rfe.ranking().iter().all(|&r| r >= 1));
    let pred = rfe.predict(&x).unwrap();
    let r2 = r2_score(&y, &pred).unwrap();
    assert!(r2 > 0.99, "r2 = {r2}");
    let row = x.row(0).to_vec();
    assert!((rfe.predict_one(&row).unwrap() - pred[0]).abs() < 1e-9);
    assert_eq!(rfe.transform(&x).unwrap().ncols(), 3);
    assert!(RFE::new(RidgeRegression::new(), 9).fit(&x, &y).is_err());
}

#[test]
fn rfecv_selects_feature_count_by_cv() {
    let (x, y) = data();
    let splits = KFold::new(4)
        .shuffle(true)
        .seed(1)
        .split(x.nrows())
        .unwrap();
    let res = RFECV::new(RidgeRegression::new())
        .fit(&x, &y, &splits, r2_score)
        .unwrap();
    assert_eq!(res.n_features, 3);
    assert_eq!(res.cv_scores.len(), 8);
    assert_eq!(res.selector.selected_indices(), &[1, 4, 6]);
}

#[test]
fn permutation_importance_ranks_informative_features() {
    let (x, y) = data();
    let model = RandomForestRegressor::new()
        .n_estimators(30)
        .seed(3)
        .fit(&x, &y)
        .unwrap();
    let pi = permutation_importance(&model, &x, &y, r2_score, 3, 7).unwrap();
    assert_eq!(pi.importances.dim(), (8, 3));
    let m = &pi.importances_mean;
    for informative in [1, 4, 6] {
        for noise in [0, 2, 3, 5, 7] {
            assert!(m[informative] > m[noise], "{m:?}");
        }
    }
}
