//! Model selection tour: successive halving, nested CV, RFECV, and permutation importance.

use mlkit::prelude::*;
use ndarray::{Array1, Array2};

#[derive(Debug, Clone, ParamSpace)]
struct Params {
    learning_rate: f64,
    max_leaf_nodes: usize,
    l2_regularization: f64,
}

fn model(p: &Params) -> HistGradientBoostingRegressor {
    HistGradientBoostingRegressor::new()
        .max_iter(60)
        .learning_rate(p.learning_rate)
        .max_leaf_nodes(p.max_leaf_nodes)
        .l2_regularization(p.l2_regularization)
}

fn main() -> Result<()> {
    // 600 rows, 6 features; only features 0, 1, 2 drive the target.
    let x = Array2::from_shape_fn((600, 6), |(i, j)| {
        ((i * (2 * j + 3) * 7919 + j * 31) % 1009) as f64 / 1009.0
    });
    let y: Array1<f64> = x
        .rows()
        .into_iter()
        .map(|r| 5.0 * (3.0 * r[0]).sin() + 4.0 * r[1] * r[1] - 3.0 * r[2])
        .collect();
    let splits = KFold::new(4).shuffle(true).seed(1).split(x.nrows())?;

    // 1. Successive halving over 27 sampled configurations.
    let sampler = Params::space()
        .learning_rate(LogUniform::new(0.02, 0.5))
        .max_leaf_nodes(IntUniform::new(4, 31))
        .l2_regularization(Choice::new([0.0, 1.0, 10.0]))
        .build()?;
    let halving = HalvingRandomSearchCV::new(model, sampler, 27).fit(&x, &y, &splits, r2_score)?;
    for round in &halving.iterations {
        println!(
            "halving round: {:>2} candidates on {:>3} rows/fold, best R2 = {:.4}",
            round.results.len(),
            round.n_resources,
            round.results[0].mean_test_score
        );
    }
    println!("best params: {:?}", halving.best_params);

    // 2. Nested CV: unbiased estimate of "grid search + refit" as a whole procedure.
    let grid = Params::grid()
        .learning_rate([0.05, 0.2])
        .max_leaf_nodes([8, 31])
        .l2_regularization([0.0])
        .build()?;
    let outer = KFold::new(3).shuffle(true).seed(2).split(x.nrows())?;
    let nested = nested_cross_val_score(
        &x,
        &y,
        &outer,
        |x_tr, y_tr| {
            let inner = KFold::new(3).split(x_tr.nrows())?;
            GridSearchCV::new(model)
                .param_grid(grid.clone())
                .fit(x_tr, y_tr, &inner, r2_score)?
                .best_estimator
                .ok_or_else(|| MlError::EmptyInput("refit disabled".into()))
        },
        r2_score,
    )?;
    println!("nested CV R2 = {:.4} ± {:.4}", nested.mean, nested.std);

    // 3. RFECV picks the feature count by cross-validation.
    let rfecv = RFECV::new(model(&halving.best_params)).fit(&x, &y, &splits, r2_score)?;
    println!(
        "RFECV kept {} features: {:?}",
        rfecv.n_features,
        rfecv.selector.selected_indices()
    );

    // 4. Permutation importance of the refitted winner.
    let best = halving.best_estimator.expect("refit enabled");
    let pi = permutation_importance(&best, &x, &y, r2_score, 5, 0)?;
    println!("permutation importance: {:.3}", pi.importances_mean);
    Ok(())
}
