//! Native Pure-Rust Gradient Boosting + `RandomizedSearchCV` + ROC-AUC example.

use mlkit::prelude::*;
use ndarray::{Array1, Array2};
use rand::Rng;

#[derive(Debug, Clone)]
struct Params {
    n_estimators: usize,
    learning_rate: f64,
    max_depth: usize,
}

fn main() -> Result<()> {
    // Generate a non-linear binary classification dataset (concentric rings + interaction)
    let n = 160;
    let mut x = Array2::<f64>::zeros((n, 3));
    let mut y = Array1::<usize>::zeros(n);
    for i in 0..n {
        let angle = (i as f64) * 0.25;
        let radius = if i % 2 == 0 { 1.0 } else { 3.2 };
        let jitter = ((i * 19) % 11) as f64 * 0.04;
        x[(i, 0)] = (radius + jitter) * angle.cos();
        x[(i, 1)] = (radius + jitter) * angle.sin();
        x[(i, 2)] = (i % 9) as f64 * 0.1; // weak noise feature
        y[i] = usize::from(i % 2 == 1);
    }

    let split = train_test_split_stratified(&x, &y, 0.25, 42)?;
    let cv_splits = StratifiedKFold::new(4)
        .shuffle(true)
        .seed(42)
        .split(&split.y_train)?;

    let search = RandomizedSearchCV::new(
        |p: &Params| {
            GradientBoostingClassifier::new()
                .n_estimators(p.n_estimators)
                .learning_rate(p.learning_rate)
                .max_depth(p.max_depth)
                .subsample(0.85)
                .seed(42)
        },
        |rng| Params {
            n_estimators: [30, 50, 80][(rng.next_u64() as usize) % 3],
            learning_rate: [0.05, 0.1, 0.2][(rng.next_u64() as usize) % 3],
            max_depth: [2, 3, 4][(rng.next_u64() as usize) % 3],
        },
        6,
    )
    .seed(7)
    .refit(true);

    let res = search.fit(&split.x_train, &split.y_train, &cv_splits, |yt, yp| {
        ClassificationMetric::F1Binary.score(yt, yp)
    })?;

    println!(
        "Best GBM params: {:?} | 4-fold CV F1 = {:.4}",
        res.best_params, res.best_score
    );

    let model = res.best_estimator.expect("refitted GBM");
    let preds = model.predict(&split.x_test)?;
    let proba = model.predict_proba(&split.x_test)?;
    let auc = roc_auc_score(&split.y_test, &proba.column(1).to_owned())?;
    let acc = accuracy(&split.y_test, &preds)?;

    println!(
        "Held-out Test Accuracy = {:.2}% | ROC-AUC = {:.4}",
        acc * 100.0,
        auc
    );
    println!("Feature importances = {:?}", model.feature_importances());

    Ok(())
}
