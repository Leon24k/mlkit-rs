# Benchmarks: `mlkit-rs` vs scikit-learn

Both sides use the **same bit-identical dataset**: 10 000 rows × 10 `SplitMix64`-hashed
uniform features, Friedman #1 regression target, and a median-split binary target.
The generator lives in [`crates/mlkit/benches/toolkit.rs`](crates/mlkit/benches/toolkit.rs)
and [`benchmarks/sklearn_bench.py`](benchmarks/sklearn_bench.py);
`tests/numerical_parity.rs` asserts the two stay identical.

```bash
cargo bench -p mlkit-rs --bench toolkit     # Rust (criterion, median)
python benchmarks/sklearn_bench.py       # scikit-learn (best of N, n_jobs=-1 where available)
```

## Results

AMD Ryzen 5 6600H (6C/12T), Windows 11, Rust 1.100 (`--release`), Python 3.13,
scikit-learn 1.9.0, NumPy 2.5. Lower is better.

| Task | mlkit-rs | scikit-learn | Speedup |
|---|---:|---:|---:|
| `StandardScaler` fit + transform | 0.27 ms | 1.41 ms | **5.1×** |
| `Ridge` fit | 0.63 ms | 1.00 ms | **1.6×** |
| `LogisticRegression` fit | 10.1 ms | 7.1 ms | 0.70× |
| `RandomForestRegressor` (50 trees, depth 8) fit | 211 ms | 286 ms | **1.4×** |
| `HistGradientBoostingRegressor` (100 iter) fit | 125 ms | 236 ms | **1.9×** |
| `HistGradientBoostingClassifier` (100 iter) fit | 193 ms | 229 ms | **1.2×** |
| `cross_val_score(Ridge, 5-fold)` | 2.2 ms | 23.4 ms | **10.8×** |
| Hist GBM `predict_one` (single row) | 3.5 µs | 960 µs | **≈270×** |
| Hist GBM batch predict (10 000 rows) | 7.1 ms | 22.0 ms | **3.1×** |

### Where scikit-learn still wins

- `LogisticRegression`: our Newton/IRLS solver is ~1.4× slower than `lbfgs` here.
- Large histogram GBM fits: at 200 000 × 20, `HistGradientBoostingRegressor` takes
  ~1.6 s vs ~1.05 s in scikit-learn (OpenMP histogram kernels with `float32` gradients).
  At 10 000 rows we are faster because there is no per-call Python/OpenMP overhead.

## Numerical parity

| Check | Result |
|---|---|
| `Ridge` coefficients and intercept (80/20 split) | equal to scikit-learn within `1e-9` |
| `Ridge` held-out R² | 0.7393 (both) |
| `HistGradientBoostingRegressor` held-out R² | ≥ 0.9856 asserted; scikit-learn 0.9906 |

Timings vary ±15 % between runs on a laptop; treat them as order-of-magnitude.
