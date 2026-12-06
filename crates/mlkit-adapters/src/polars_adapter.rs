//! Polars interop: convert [`DataFrame`] ⇄ [`Table`].
//!
//! Numeric and boolean columns become [`Column::Float`] (via a cast to `Float64`);
//! string columns become [`Column::Categorical`]. Nulls map to `None`.

use mlkit_core::{Column, MlError, Result, Table};
use polars::prelude::{Column as PlColumn, DataFrame, DataType as PlType};

/// Convert a Polars [`DataFrame`] into an `mlkit` [`Table`].
pub fn table_from_dataframe(df: &DataFrame) -> Result<Table> {
    let columns = df
        .columns()
        .iter()
        .map(|col| {
            let name = col.name().to_string();
            let column = if col.dtype() == &PlType::String {
                Column::Categorical(
                    col.str()
                        .map_err(ext)?
                        .iter()
                        .map(|v| v.map(str::to_owned))
                        .collect(),
                )
            } else if col.dtype().is_primitive_numeric() || col.dtype() == &PlType::Boolean {
                let cast = col.cast(&PlType::Float64).map_err(ext)?;
                Column::Float(cast.f64().map_err(ext)?.iter().collect())
            } else {
                return Err(MlError::SchemaMismatch(format!(
                    "column `{name}` has unsupported Polars type {}",
                    col.dtype()
                )));
            };
            Ok((name, column))
        })
        .collect::<Result<Vec<_>>>()?;
    Table::new(columns)
}

/// Convert an `mlkit` [`Table`] into a Polars [`DataFrame`] (`Float64` / `String` columns).
pub fn table_to_dataframe(table: &Table) -> Result<DataFrame> {
    let columns = table
        .schema()
        .fields()
        .iter()
        .enumerate()
        .map(|(i, field)| {
            Ok(match table.column_at(i)? {
                Column::Float(v) => PlColumn::new(field.name.as_str().into(), v),
                Column::Categorical(v) => PlColumn::new(field.name.as_str().into(), v),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    DataFrame::new(table.n_rows(), columns).map_err(ext)
}

#[allow(clippy::needless_pass_by_value)]
fn ext(e: polars::error::PolarsError) -> MlError {
    MlError::External(e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataframe_roundtrip() {
        let df = DataFrame::new(
            3,
            vec![
                PlColumn::new("age".into(), [Some(20i64), None, Some(40)]),
                PlColumn::new("ok".into(), [true, false, true]),
                PlColumn::new("city".into(), [Some("JKT"), Some("BDG"), None]),
            ],
        )
        .unwrap();
        let table = table_from_dataframe(&df).unwrap();
        assert_eq!(
            table.column("age").unwrap().as_float().unwrap(),
            &[Some(20.0), None, Some(40.0)]
        );
        assert_eq!(
            table.column("ok").unwrap().as_float().unwrap(),
            &[Some(1.0), Some(0.0), Some(1.0)]
        );
        let back = table_to_dataframe(&table).unwrap();
        assert_eq!(back.height(), 3);
        let again = table_from_dataframe(&back).unwrap();
        assert_eq!(
            again.column("city").unwrap().as_categorical().unwrap(),
            table.column("city").unwrap().as_categorical().unwrap()
        );
    }
}
