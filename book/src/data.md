# Data: `Array2` and `Table`

- **`ndarray::Array2<f64>`** — dense numeric matrices; every model accepts it.
- **`Table`** — column-oriented, schema-checked, mixed numeric (`Column::Float`) and
  categorical (`Column::Categorical`) data with nulls (`Option`). Build one with
  `Table::from_csv_str`, `Table::builder()`, or `Table::from_array2`.
- **`Row`** — one record (`Row::new().with("age", 34.0).with("city", "Jakarta")`),
  used for online prediction. A `null` of either kind counts as missing, which is
  what you get from JSON.

Both `Array2<f64>` and `Table` implement `SampleSet`, so splitters, CV, and search
operate on raw tables and refit preprocessing per fold (no leakage).

## Arrow and Polars

```toml
mlkit = { package = "mlkit-rs", version = "1", features = ["arrow"] }   # or "polars"
```

```rust,ignore
use mlkit::adapters::{table_from_record_batch, table_to_record_batch};
use mlkit::adapters::{table_from_dataframe, table_to_dataframe};

let table = table_from_record_batch(&batch)?; // numeric/bool -> Float, utf8/dictionary -> Categorical
let df = table_to_dataframe(&table)?;
```
