//! Schema-aware mixed-type tabular data representation for heterogeneous ML pipelines.
//!
//! Unlike homogeneous `ndarray::Array2<f64>`, real-world tabular datasets combine
//! nullable numeric columns and string categorical columns. [`Table`] stores columns
//! with an explicit [`Schema`] so [`mlkit-pipeline`](https://docs.rs/mlkit-pipeline)'s
//! `ColumnTransformer` can route each column to the right imputer, scaler, or encoder
//! and validate feature schemas at inference time.

use std::collections::BTreeMap;

use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::error::{MlError, Result};
use crate::traits::SampleSet;

/// Supported column data types in a [`Table`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DataType {
    /// 64-bit floating-point numeric column (nullable / supports missing values).
    Float,
    /// UTF-8 string categorical column (nullable / supports missing values).
    Categorical,
}

/// Metadata describing a single column in a [`Schema`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Field {
    /// Column name.
    pub name: String,
    /// Column data type.
    pub dtype: DataType,
}

impl Field {
    /// Create a new [`Field`].
    pub fn new(name: impl Into<String>, dtype: DataType) -> Self {
        Self {
            name: name.into(),
            dtype,
        }
    }
}

/// Ordered column schema for a [`Table`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Schema {
    fields: Vec<Field>,
}

impl Schema {
    /// Construct a schema from fields, validating that column names are unique.
    pub fn new(fields: Vec<Field>) -> Result<Self> {
        let mut seen = std::collections::HashSet::with_capacity(fields.len());
        for field in &fields {
            if !seen.insert(field.name.as_str()) {
                return Err(MlError::SchemaMismatch(format!(
                    "duplicate column name `{}`",
                    field.name
                )));
            }
        }
        Ok(Self { fields })
    }

    /// All fields in column order.
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    /// Number of columns in the schema.
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// Returns `true` if the schema has zero columns.
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Look up the index of a column by name.
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|f| f.name == name)
    }

    /// Look up a [`Field`] by name.
    pub fn field(&self, name: &str) -> Option<&Field> {
        self.fields.iter().find(|f| f.name == name)
    }

    /// Validate that another schema contains all required columns with matching types.
    pub fn validate_compatible(&self, other: &Self) -> Result<()> {
        for expected in &self.fields {
            match other.field(&expected.name) {
                None => {
                    return Err(MlError::SchemaMismatch(format!(
                        "missing required column `{}`",
                        expected.name
                    )));
                }
                Some(actual) if actual.dtype != expected.dtype => {
                    return Err(MlError::SchemaMismatch(format!(
                        "column `{}` expected {:?}, got {:?}",
                        expected.name, expected.dtype, actual.dtype
                    )));
                }
                Some(_) => {}
            }
        }
        Ok(())
    }
}

/// Column storage backing a [`Table`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Column {
    /// Nullable float values (`None` or `NaN` represent missing data).
    Float(Vec<Option<f64>>),
    /// Nullable categorical string values.
    Categorical(Vec<Option<String>>),
}

impl Column {
    /// Create a numeric column from plain `f64` values, mapping `NaN` to `None`.
    pub fn from_floats(values: impl IntoIterator<Item = f64>) -> Self {
        Self::Float(
            values
                .into_iter()
                .map(|v| if v.is_nan() { None } else { Some(v) })
                .collect(),
        )
    }

    /// Create a numeric column from optional `f64` values, mapping `Some(NaN)` to `None`.
    pub fn from_opt_floats(values: impl IntoIterator<Item = Option<f64>>) -> Self {
        Self::Float(
            values
                .into_iter()
                .map(|v| v.filter(|x| !x.is_nan()))
                .collect(),
        )
    }

    /// Create a categorical column from string slices or `String`s.
    pub fn from_categories<S: Into<String>>(values: impl IntoIterator<Item = S>) -> Self {
        Self::Categorical(values.into_iter().map(|s| Some(s.into())).collect())
    }

    /// Create a nullable categorical column.
    pub fn from_opt_categories<S: Into<String>>(
        values: impl IntoIterator<Item = Option<S>>,
    ) -> Self {
        Self::Categorical(values.into_iter().map(|v| v.map(Into::into)).collect())
    }

    /// Data type of this column.
    pub fn dtype(&self) -> DataType {
        match self {
            Self::Float(_) => DataType::Float,
            Self::Categorical(_) => DataType::Categorical,
        }
    }

    /// Number of entries in this column.
    pub fn len(&self) -> usize {
        match self {
            Self::Float(v) => v.len(),
            Self::Categorical(v) => v.len(),
        }
    }

    /// Returns `true` if the column has zero entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow as float slice if this is a [`Column::Float`].
    pub fn as_float(&self) -> Option<&[Option<f64>]> {
        match self {
            Self::Float(v) => Some(v),
            Self::Categorical(_) => None,
        }
    }

    /// Borrow as categorical slice if this is a [`Column::Categorical`].
    pub fn as_categorical(&self) -> Option<&[Option<String>]> {
        match self {
            Self::Categorical(v) => Some(v),
            Self::Float(_) => None,
        }
    }

    /// Subset the column by row indices.
    pub fn select(&self, indices: &[usize]) -> Result<Self> {
        let len = self.len();
        match self {
            Self::Float(v) => {
                let mut out = Vec::with_capacity(indices.len());
                for &i in indices {
                    if i >= len {
                        return Err(MlError::ShapeMismatch(format!(
                            "row index {i} out of bounds for column of length {len}"
                        )));
                    }
                    out.push(v[i]);
                }
                Ok(Self::Float(out))
            }
            Self::Categorical(v) => {
                let mut out = Vec::with_capacity(indices.len());
                for &i in indices {
                    if i >= len {
                        return Err(MlError::ShapeMismatch(format!(
                            "row index {i} out of bounds for column of length {len}"
                        )));
                    }
                    out.push(v[i].clone());
                }
                Ok(Self::Categorical(out))
            }
        }
    }
}

/// A single heterogeneous cell value used in [`Row`] for online single-record inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CellValue {
    /// Nullable numeric value.
    Float(Option<f64>),
    /// Nullable categorical string value.
    Categorical(Option<String>),
}

impl From<f64> for CellValue {
    fn from(v: f64) -> Self {
        if v.is_nan() {
            Self::Float(None)
        } else {
            Self::Float(Some(v))
        }
    }
}

impl From<Option<f64>> for CellValue {
    fn from(v: Option<f64>) -> Self {
        Self::Float(v.filter(|x| !x.is_nan()))
    }
}

impl From<&str> for CellValue {
    fn from(v: &str) -> Self {
        Self::Categorical(Some(v.to_owned()))
    }
}

impl From<String> for CellValue {
    fn from(v: String) -> Self {
        Self::Categorical(Some(v))
    }
}

impl From<Option<&str>> for CellValue {
    fn from(v: Option<&str>) -> Self {
        Self::Categorical(v.map(ToOwned::to_owned))
    }
}

impl From<Option<String>> for CellValue {
    fn from(v: Option<String>) -> Self {
        Self::Categorical(v)
    }
}

/// A single named record for low-latency single-row inference (`predict_one` / `transform_one`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Row {
    values: BTreeMap<String, CellValue>,
}

impl Row {
    /// Create an empty [`Row`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Builder method inserting a named cell value.
    pub fn with(mut self, name: impl Into<String>, value: impl Into<CellValue>) -> Self {
        self.values.insert(name.into(), value.into());
        self
    }

    /// Insert a named cell value in place.
    pub fn insert(&mut self, name: impl Into<String>, value: impl Into<CellValue>) {
        self.values.insert(name.into(), value.into());
    }

    /// Get a cell value by column name.
    pub fn get(&self, name: &str) -> Option<&CellValue> {
        self.values.get(name)
    }

    /// Get a numeric cell value by column name (a null of either kind reads as `None`).
    pub fn get_float(&self, name: &str) -> Result<Option<f64>> {
        match self.values.get(name) {
            Some(CellValue::Float(v)) => Ok(*v),
            // A null carries no type (e.g. JSON `null`), so it is missing for either kind.
            Some(CellValue::Categorical(None)) => Ok(None),
            Some(CellValue::Categorical(_)) => Err(MlError::SchemaMismatch(format!(
                "column `{name}` expected Float, got Categorical"
            ))),
            None => Err(MlError::SchemaMismatch(format!(
                "missing column `{name}` in row"
            ))),
        }
    }

    /// Get a categorical cell value by column name (a null of either kind reads as `None`).
    pub fn get_categorical(&self, name: &str) -> Result<Option<&str>> {
        match self.values.get(name) {
            Some(CellValue::Categorical(v)) => Ok(v.as_deref()),
            Some(CellValue::Float(None)) => Ok(None),
            Some(CellValue::Float(_)) => Err(MlError::SchemaMismatch(format!(
                "column `{name}` expected Categorical, got Float"
            ))),
            None => Err(MlError::SchemaMismatch(format!(
                "missing column `{name}` in row"
            ))),
        }
    }
}

/// Schema-aware, column-oriented tabular dataset supporting mixed numeric and categorical features.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Table {
    schema: Schema,
    columns: Vec<Column>,
    n_rows: usize,
}

impl Table {
    /// Construct a [`Table`] from `(name, Column)` pairs, validating uniform row counts
    /// and unique column names.
    pub fn new(named_columns: Vec<(String, Column)>) -> Result<Self> {
        if named_columns.is_empty() {
            return Err(MlError::EmptyInput(
                "table must contain at least one column".to_owned(),
            ));
        }

        let n_rows = named_columns[0].1.len();
        let mut fields = Vec::with_capacity(named_columns.len());
        let mut columns = Vec::with_capacity(named_columns.len());

        for (name, col) in named_columns {
            if col.len() != n_rows {
                return Err(MlError::ShapeMismatch(format!(
                    "column `{name}` has length {}, expected {n_rows}",
                    col.len()
                )));
            }
            fields.push(Field::new(name, col.dtype()));
            columns.push(col);
        }

        let schema = Schema::new(fields)?;
        Ok(Self {
            schema,
            columns,
            n_rows,
        })
    }

    /// Start building a [`Table`] fluently.
    pub fn builder() -> TableBuilder {
        TableBuilder::default()
    }

    /// Parse a simple RFC-4180-style CSV string with a header row, automatically inferring
    /// numeric vs. categorical column types. Empty strings, `"NA"`, `"NaN"`, and `"null"`
    /// are parsed as missing values.
    pub fn from_csv_str(csv: &str) -> Result<Self> {
        let mut lines = csv.lines().map(str::trim).filter(|line| !line.is_empty());

        let header_line = lines
            .next()
            .ok_or_else(|| MlError::EmptyInput("CSV input is empty".to_owned()))?;
        let headers: Vec<String> = split_csv_line(header_line);
        if headers.is_empty() {
            return Err(MlError::EmptyInput("CSV header has no columns".to_owned()));
        }

        let n_cols = headers.len();
        let mut raw_cols: Vec<Vec<Option<String>>> = vec![Vec::new(); n_cols];

        for (row_idx, line) in lines.enumerate() {
            let cells = split_csv_line(line);
            if cells.len() != n_cols {
                return Err(MlError::ShapeMismatch(format!(
                    "CSV row {} has {} fields, expected {n_cols}",
                    row_idx + 1,
                    cells.len()
                )));
            }
            for (c, cell) in cells.into_iter().enumerate() {
                let is_missing = cell.is_empty()
                    || cell.eq_ignore_ascii_case("na")
                    || cell.eq_ignore_ascii_case("nan")
                    || cell.eq_ignore_ascii_case("null");
                raw_cols[c].push(if is_missing { None } else { Some(cell) });
            }
        }

        let mut named_columns = Vec::with_capacity(n_cols);
        for (name, values) in headers.into_iter().zip(raw_cols) {
            let all_numeric = values
                .iter()
                .all(|v| v.as_deref().is_none_or(|s| s.parse::<f64>().is_ok()));
            let has_any = values.iter().any(Option::is_some);
            let column = if all_numeric && has_any {
                let floats = values
                    .into_iter()
                    .map(|v| {
                        v.and_then(|s| s.parse::<f64>().ok())
                            .filter(|x| !x.is_nan())
                    })
                    .collect();
                Column::Float(floats)
            } else {
                Column::Categorical(values)
            };
            named_columns.push((name, column));
        }

        Self::new(named_columns)
    }

    /// Construct an all-float [`Table`] from an [`Array2<f64>`] and optional column names.
    pub fn from_array2(array: &Array2<f64>, names: Option<Vec<String>>) -> Result<Self> {
        let n_cols = array.ncols();
        if n_cols == 0 {
            return Err(MlError::EmptyInput("array has zero columns".to_owned()));
        }
        let col_names = match names {
            Some(v) => {
                if v.len() != n_cols {
                    return Err(MlError::ShapeMismatch(format!(
                        "provided {} column names for matrix with {n_cols} columns",
                        v.len()
                    )));
                }
                v
            }
            None => (0..n_cols).map(|i| format!("x{i}")).collect(),
        };

        let mut named_columns = Vec::with_capacity(n_cols);
        for (c, name) in col_names.into_iter().enumerate() {
            let col = array.column(c);
            named_columns.push((name, Column::from_floats(col.iter().copied())));
        }
        Self::new(named_columns)
    }

    /// Convert an all-numeric [`Table`] into an [`Array2<f64>`], encoding missing values as `NaN`.
    pub fn to_array2(&self) -> Result<Array2<f64>> {
        let n_cols = self.columns.len();
        let mut data = vec![f64::NAN; self.n_rows * n_cols];
        for (c, col) in self.columns.iter().enumerate() {
            let floats = col.as_float().ok_or_else(|| {
                MlError::SchemaMismatch(format!(
                    "column `{}` is categorical and cannot be converted directly to Array2<f64>",
                    self.schema.fields()[c].name
                ))
            })?;
            for (r, val) in floats.iter().enumerate() {
                data[r * n_cols + c] = val.unwrap_or(f64::NAN);
            }
        }
        Array2::from_shape_vec((self.n_rows, n_cols), data)
            .map_err(|e| MlError::ShapeMismatch(e.to_string()))
    }

    /// Schema describing the table's columns.
    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    /// Number of rows in the table.
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Number of columns in the table.
    pub fn n_cols(&self) -> usize {
        self.columns.len()
    }

    /// Borrow a column by name.
    pub fn column(&self, name: &str) -> Result<&Column> {
        let idx = self
            .schema
            .index_of(name)
            .ok_or_else(|| MlError::SchemaMismatch(format!("unknown column `{name}`")))?;
        Ok(&self.columns[idx])
    }

    /// Borrow a column by positional index.
    pub fn column_at(&self, index: usize) -> Result<&Column> {
        self.columns.get(index).ok_or_else(|| {
            MlError::SchemaMismatch(format!(
                "column index {index} out of bounds for table with {} columns",
                self.columns.len()
            ))
        })
    }

    /// Extract a single [`Row`] by index.
    pub fn row(&self, index: usize) -> Result<Row> {
        if index >= self.n_rows {
            return Err(MlError::ShapeMismatch(format!(
                "row index {index} out of bounds for table with {} rows",
                self.n_rows
            )));
        }
        let mut row = Row::new();
        for (field, col) in self.schema.fields().iter().zip(&self.columns) {
            let cell = match col {
                Column::Float(v) => CellValue::Float(v[index]),
                Column::Categorical(v) => CellValue::Categorical(v[index].clone()),
            };
            row.insert(field.name.clone(), cell);
        }
        Ok(row)
    }

    /// Return a new [`Table`] containing only the specified columns in order.
    pub fn select_columns(&self, names: &[&str]) -> Result<Self> {
        let mut cols = Vec::with_capacity(names.len());
        for &name in names {
            let col = self.column(name)?.clone();
            cols.push((name.to_owned(), col));
        }
        Self::new(cols)
    }

    /// Drop a column by name and return a new [`Table`] alongside the removed [`Column`].
    pub fn split_column(&self, target_col: &str) -> Result<(Self, Column)> {
        let idx = self
            .schema
            .index_of(target_col)
            .ok_or_else(|| MlError::SchemaMismatch(format!("unknown column `{target_col}`")))?;
        let target = self.columns[idx].clone();
        let remaining: Vec<(String, Column)> = self
            .schema
            .fields()
            .iter()
            .zip(&self.columns)
            .enumerate()
            .filter(|&(i, _)| i != idx)
            .map(|(_, (f, c))| (f.name.clone(), c.clone()))
            .collect();
        Ok((Self::new(remaining)?, target))
    }
}

impl SampleSet for Table {
    fn n_samples(&self) -> usize {
        self.n_rows
    }

    fn select_rows(&self, indices: &[usize]) -> Result<Self> {
        let mut named = Vec::with_capacity(self.columns.len());
        for (field, col) in self.schema.fields().iter().zip(&self.columns) {
            named.push((field.name.clone(), col.select(indices)?));
        }
        Self::new(named)
    }
}

/// Fluent builder for constructing a [`Table`].
#[derive(Debug, Default)]
pub struct TableBuilder {
    columns: Vec<(String, Column)>,
}

impl TableBuilder {
    /// Add a numeric column (maps `NaN` to missing).
    pub fn float_col(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = f64>,
    ) -> Self {
        self.columns
            .push((name.into(), Column::from_floats(values)));
        self
    }

    /// Add a nullable numeric column.
    pub fn opt_float_col(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = Option<f64>>,
    ) -> Self {
        self.columns
            .push((name.into(), Column::from_opt_floats(values)));
        self
    }

    /// Add a categorical string column.
    pub fn cat_col<S: Into<String>>(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = S>,
    ) -> Self {
        self.columns
            .push((name.into(), Column::from_categories(values)));
        self
    }

    /// Add a nullable categorical string column.
    pub fn opt_cat_col<S: Into<String>>(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = Option<S>>,
    ) -> Self {
        self.columns
            .push((name.into(), Column::from_opt_categories(values)));
        self
    }

    /// Finalize and validate the [`Table`].
    pub fn build(self) -> Result<Table> {
        Table::new(self.columns)
    }
}

fn split_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            '"' if in_quotes => {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            }
            '"' => {
                in_quotes = true;
            }
            ',' if !in_quotes => {
                fields.push(current.trim().to_owned());
                current.clear();
            }
            other => current.push(other),
        }
    }
    fields.push(current.trim().to_owned());
    fields
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_csv_parsing_and_row_selection() {
        let csv = "age,city,income\n25,Jakarta,5000\nNA,Bandung,7500\n40,,NA\n";
        let table = Table::from_csv_str(csv).unwrap();
        assert_eq!(table.n_rows(), 3);
        assert_eq!(table.n_cols(), 3);
        assert_eq!(table.schema().field("age").unwrap().dtype, DataType::Float);
        assert_eq!(
            table.schema().field("city").unwrap().dtype,
            DataType::Categorical
        );

        let sub = table.select_rows(&[0, 2]).unwrap();
        assert_eq!(sub.n_rows(), 2);
        assert_eq!(sub.row(0).unwrap().get_float("age").unwrap(), Some(25.0));
        assert_eq!(sub.row(1).unwrap().get_categorical("city").unwrap(), None);
    }
}
