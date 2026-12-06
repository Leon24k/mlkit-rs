//! Criterion benchmarks. Run with `cargo bench -p mlkit`.
//!
//! The dataset generator is bit-identical to `benchmarks/sklearn_bench.py`, so the
//! numbers are directly comparable with scikit-learn (see `BENCHMARKS.md`).

use criterion::{Criterion, criterion_group, criterion_main};
use mlkit::prelude::*;
use ndarray::{Array1, Array2};
use std::hint::black_box;

const N: usize = 10_000;
const D: usize = 10;

/// `SplitMix64` hash of `k` mapped to `[0, 1)`; bit-identical to the `NumPy` version.
fn unit(k: u64) -> f64 {
    let mut z = k.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// Hashed uniform features + Friedman #1 target (+ median-split binary target).
fn dataset() -> (Array2<f64>, Array1<f64>, Array1<usize>) {
    let x = Array2::from_shape_fn((N, D), |(i, j)| unit((i * D + j) as u64));
    let y: Array1<f64> = x
        .rows()
        .into_iter()
        .map(|r| {
            10.0 * (std::f64::consts::PI * r[0] * r[1]).sin()
                + 20.0 * (r[2] - 0.5).powi(2)
                + 10.0 * r[3]
                + 5.0 * r[4]
        })
        .collect();
    let mut sorted = y.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[N / 2];
    let yc = y.mapv(|v| usize::from(v > median));
    (x, y, yc)
}

fn benches(c: &mut Criterion) {
    let (x, y, yc) = dataset();
    let mut g = c.benchmark_group("fit");
    g.sample_size(10);
    g.bench_function("standard_scaler", |b| {
        b.iter(|| {
            StandardScaler::new()
                .fit_transform(black_box(&x), &())
                .unwrap()
        });
    });
    g.bench_function("ridge", |b| {
        b.iter(|| RidgeRegression::new().fit(black_box(&x), &y).unwrap());
    });
    g.bench_function("logistic", |b| {
        b.iter(|| LogisticRegression::new().fit(black_box(&x), &yc).unwrap());
    });
    g.bench_function("random_forest_50", |b| {
        b.iter(|| {
            RandomForestRegressor::new()
                .n_estimators(50)
                .max_depth(8)
                .fit(black_box(&x), &y)
                .unwrap()
        });
    });
    g.bench_function("hist_gbm_regressor_100", |b| {
        b.iter(|| {
            HistGradientBoostingRegressor::new()
                .max_iter(100)
                .fit(black_box(&x), &y)
                .unwrap()
        });
    });
    g.bench_function("hist_gbm_classifier_100", |b| {
        b.iter(|| {
            HistGradientBoostingClassifier::new()
                .max_iter(100)
                .fit(black_box(&x), &yc)
                .unwrap()
        });
    });
    g.bench_function("cross_val_score_ridge_5fold", |b| {
        let splits = KFold::new(5).split(N).unwrap();
        b.iter(|| {
            cross_val_score(
                &RidgeRegression::new(),
                black_box(&x),
                &y,
                &splits,
                r2_score,
            )
            .unwrap()
        });
    });
    g.finish();

    let mut g = c.benchmark_group("predict");
    let hist = HistGradientBoostingRegressor::new()
        .max_iter(100)
        .fit(&x, &y)
        .unwrap();
    let row = x.row(0).to_vec();
    g.bench_function("hist_gbm_predict_one", |b| {
        b.iter(|| hist.predict_one(black_box(&row)).unwrap());
    });
    g.bench_function("hist_gbm_predict_batch_10k", |b| {
        b.iter(|| hist.predict(black_box(&x)).unwrap());
    });
    g.finish();
}

criterion_group!(toolkit, benches);
criterion_main!(toolkit);
