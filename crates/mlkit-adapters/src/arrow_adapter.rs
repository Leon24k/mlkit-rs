//! Apache Arrow interop: convert [`RecordBatch`] ⇄ [`Table`].
//!
//! Numeric and boolean arrays become [`Column::Float`]; `Utf8`, `LargeUtf8`,
//! `Utf8View`, and string dictionaries become [`Column::Categorical`]. Nulls map to `None`.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef, Float64Array, RecordBatch, StringArray};
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use mlkit_core::{Column, MlError, Result, Table};

/// Convert an Arrow [`RecordBatch`] into an `mlkit` [`Table`].
pub fn table_from_record_batch(batch: &RecordBatch) -> Result<Table> {
    let schema = batch.schema();
    let columns = schema
        .fields()
        .iter()
        .zip(batch.columns())
        .map(|(field, array)| {
            Ok((
                field.name().clone(),
                column_from_arrow(field.name(), array)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    Table::new(columns)
}

/// Convert an `mlkit` [`Table`] into an Arrow [`RecordBatch`] (`Float64` / `Utf8` columns).
pub fn table_to_record_batch(table: &Table) -> Result<RecordBatch> {
    let mut fields = Vec::with_capacity(table.n_cols());
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(table.n_cols());
    for (i, field) in table.schema().fields().iter().enumerate() {
        match table.column_at(i)? {
            Column::Float(v) => {
                fields.push(ArrowField::new(&field.name, ArrowType::Float64, true));
                arrays.push(Arc::new(Float64Array::from(v.clone())));
            }
            Column::Categorical(v) => {
                fields.push(ArrowField::new(&field.name, ArrowType::Utf8, true));
                arrays.push(Arc::new(StringArray::from(v.clone())));
            }
        }
    }
    RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), arrays)
        .map_err(|e| MlError::External(e.to_string()))
}

macro_rules! numeric {
    ($array:expr, $($t:ty),*) => {
        $(
            if let Some(a) = $array.as_primitive_opt::<$t>() {
                return Ok(Column::Float(a.iter().map(|v| v.map(|v| v as f64)).collect()));
            }
        )*
    };
}

#[allow(clippy::cast_lossless)] // macro covers i64/u64 too, where `as` is the only option
fn column_from_arrow(name: &str, array: &ArrayRef) -> Result<Column> {
    numeric!(
        array,
        Float64Type,
        Float32Type,
        Int8Type,
        Int16Type,
        Int32Type,
        Int64Type,
        UInt8Type,
        UInt16Type,
        UInt32Type,
        UInt64Type
    );
    if let Some(a) = array.as_boolean_opt() {
        return Ok(Column::Float(a.iter().map(|v| v.map(f64::from)).collect()));
    }
    if let Some(cats) = strings(array) {
        return Ok(Column::Categorical(cats));
    }
    if let Some(dict) = array.as_any_dictionary_opt() {
        let values = strings(dict.values()).ok_or_else(|| unsupported(name, array))?;
        let keys = dict.normalized_keys();
        return Ok(Column::Categorical(
            (0..array.len())
                .map(|i| {
                    if array.is_null(i) {
                        None
                    } else {
                        values[keys[i]].clone()
                    }
                })
                .collect(),
        ));
    }
    Err(unsupported(name, array))
}

fn strings(array: &ArrayRef) -> Option<Vec<Option<String>>> {
    let own = |v: Option<&str>| v.map(str::to_owned);
    match array.data_type() {
        ArrowType::Utf8 => Some(array.as_string::<i32>().iter().map(own).collect()),
        ArrowType::LargeUtf8 => Some(array.as_string::<i64>().iter().map(own).collect()),
        ArrowType::Utf8View => Some(array.as_string_view().iter().map(own).collect()),
        _ => None,
    }
}

fn unsupported(name: &str, array: &ArrayRef) -> MlError {
    MlError::SchemaMismatch(format!(
        "column `{name}` has unsupported Arrow type {}",
        array.data_type()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{BooleanArray, DictionaryArray, Int32Array};

    #[test]
    fn record_batch_roundtrip() {
        let dict: DictionaryArray<Int32Type> =
            vec![Some("a"), None, Some("b")].into_iter().collect();
        let batch = RecordBatch::try_from_iter([
            (
                "i",
                Arc::new(Int32Array::from(vec![Some(1), None, Some(3)])) as ArrayRef,
            ),
            (
                "b",
                Arc::new(BooleanArray::from(vec![true, false, true])) as ArrayRef,
            ),
            (
                "s",
                Arc::new(StringArray::from(vec![Some("x"), Some("y"), None])) as ArrayRef,
            ),
            ("d", Arc::new(dict) as ArrayRef),
        ])
        .unwrap();
        let table = table_from_record_batch(&batch).unwrap();
        assert_eq!(
            table.column("i").unwrap().as_float().unwrap(),
            &[Some(1.0), None, Some(3.0)]
        );
        assert_eq!(
            table.column("b").unwrap().as_float().unwrap(),
            &[Some(1.0), Some(0.0), Some(1.0)]
        );
        assert_eq!(
            table.column("d").unwrap().as_categorical().unwrap(),
            &[Some("a".to_owned()), None, Some("b".to_owned())]
        );

        let back = table_to_record_batch(&table).unwrap();
        assert_eq!(back.num_rows(), 3);
        let again = table_from_record_batch(&back).unwrap();
        assert_eq!(
            again.column("s").unwrap().as_categorical().unwrap(),
            table.column("s").unwrap().as_categorical().unwrap()
        );
    }
}
