//! Successive halving and nested cross-validation.

use mlkit::prelude::*;
use ndarray::{Array1, Array2};

#[derive(Debug, Clone, PartialEq, ParamSpace)]
struct P {
    alpha: f64,
}

fn data() -> (Array2<f64>, Array1<f64>) {
    let n = 270;
    let x = Array2::from_shape_fn((n, 4), |(i, j)| ((i * (j + 2) * 131) % 97) as f64 / 97.0);
    let y = x
        .rows()
        .into_iter()
        .map(|r| 3.0 * r[0] - 2.0 * r[2] + r[3])
        .collect();
    (x, y)
}

#[test]
fn halving_grid_shrinks_pool_and_grows_budget() {
    let (x, y) = data();
    let splits = KFold::new(3)
        .shuffle(true)
        .seed(0)
        .split(x.nrows())
        .unwrap();
    let grid = P::grid()
        .alpha([1e-6, 1e-4, 1e-2, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0])
        .build()
        .unwrap();
    let res = HalvingGridSearchCV::new(|p: &P| RidgeRegression::new().alpha(p.alpha))
        .param_grid(grid)
        .fit(&x, &y, &splits, r2_score)
        .unwrap();
    let sizes: Vec<usize> = res.iterations.iter().map(|it| it.results.len()).collect();
    assert_eq!(sizes, vec![9, 3]);
    let budgets: Vec<usize> = res.iterations.iter().map(|it| it.n_resources).collect();
    assert_eq!(budgets, vec![60, 180]);
    assert!(res.best_params.alpha <= 1e-2, "{:?}", res.best_params);
    assert!(res.best_score > 0.99);
    assert!(res.best_estimator.is_some());
}

#[test]
fn halving_random_and_nested_cv() {
    let (x, y) = data();
    let splits = KFold::new(3).split(x.nrows()).unwrap();
    let sampler = P::space()
        .alpha(LogUniform::new(1e-6, 100.0))
        .build()
        .unwrap();
    let res =
        HalvingRandomSearchCV::new(|p: &P| RidgeRegression::new().alpha(p.alpha), sampler, 10)
            .factor(2)
            .fit(&x, &y, &splits, r2_score)
            .unwrap();
    assert_eq!(res.iterations[0].results.len(), 10);
    assert!(
        res.iterations
            .windows(2)
            .all(|w| w[1].n_resources > w[0].n_resources)
    );

    let outer = KFold::new(3)
        .shuffle(true)
        .seed(5)
        .split(x.nrows())
        .unwrap();
    let summary = nested_cross_val_score(
        &x,
        &y,
        &outer,
        |x_tr, y_tr| {
            let inner = KFold::new(3).split(x_tr.nrows())?;
            GridSearchCV::new(|p: &P| RidgeRegression::new().alpha(p.alpha))
                .param_grid(P::grid().alpha([1e-4, 1.0, 100.0]).build()?)
                .fit(x_tr, y_tr, &inner, r2_score)?
                .best_estimator
                .ok_or_else(|| MlError::EmptyInput("refit disabled".into()))
        },
        r2_score,
    )
    .unwrap();
    assert_eq!(summary.fold_scores.len(), 3);
    assert!(summary.mean > 0.99);
}
