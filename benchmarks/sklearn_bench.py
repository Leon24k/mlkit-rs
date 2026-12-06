"""scikit-learn side of the mlkit-rs benchmark (see BENCHMARKS.md).

Uses the exact same SplitMix64-hash dataset as crates/mlkit/benches/toolkit.rs.
Reports the best wall-clock of several runs, plus held-out quality for parity.

    python benchmarks/sklearn_bench.py
"""

import time

import numpy as np
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

N, D = 10_000, 10


def unit(k):
    """SplitMix64 hash mapped to [0, 1); bit-identical to the Rust version."""
    z = k + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def dataset():
    with np.errstate(over="ignore"):
        x = unit(np.arange(N * D, dtype=np.uint64)).reshape(N, D)
    y = (10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2
         + 10 * x[:, 3] + 5 * x[:, 4])
    yc = (y > np.sort(y)[N // 2]).astype(int)
    return x, y, yc


def best_of(fn, repeats):
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def main():
    x, y, yc = dataset()
    cases = {
        "fit/standard_scaler": (lambda: StandardScaler().fit_transform(x), 10),
        "fit/ridge": (lambda: Ridge().fit(x, y), 10),
        "fit/logistic": (lambda: LogisticRegression().fit(x, yc), 10),
        "fit/random_forest_50": (lambda: RandomForestRegressor(
            n_estimators=50, max_depth=8, max_features=1.0, n_jobs=-1).fit(x, y), 3),
        "fit/hist_gbm_regressor_100": (lambda: HistGradientBoostingRegressor(
            max_iter=100, early_stopping=False).fit(x, y), 3),
        "fit/hist_gbm_classifier_100": (lambda: HistGradientBoostingClassifier(
            max_iter=100, early_stopping=False).fit(x, yc), 3),
        "fit/cross_val_score_ridge_5fold": (lambda: cross_val_score(
            Ridge(), x, y, cv=KFold(5), scoring="r2", n_jobs=-1), 5),
    }
    for name, (fn, repeats) in cases.items():
        print(f"{name:40s} {best_of(fn, repeats) * 1e3:10.3f} ms")

    hist = HistGradientBoostingRegressor(max_iter=100, early_stopping=False).fit(x, y)
    row = x[:1]
    t = best_of(lambda: [hist.predict(row) for _ in range(100)], 5) / 100
    print(f"{'predict/hist_gbm_predict_one':40s} {t * 1e6:10.3f} us")
    t = best_of(lambda: hist.predict(x), 5)
    print(f"{'predict/hist_gbm_predict_batch_10k':40s} {t * 1e3:10.3f} ms")

    # Parity: train on the first 80%, R^2 on the last 20%.
    cut = int(N * 0.8)
    for name, model in [("ridge", Ridge()), ("hist_gbm_regressor_100",
                        HistGradientBoostingRegressor(max_iter=100, early_stopping=False))]:
        r2 = model.fit(x[:cut], y[:cut]).score(x[cut:], y[cut:])
        print(f"{'parity/' + name + '_r2':40s} {r2:10.4f}")


if __name__ == "__main__":
    main()
