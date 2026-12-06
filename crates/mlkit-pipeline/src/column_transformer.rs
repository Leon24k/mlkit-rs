//! Heterogeneous tabular [`ColumnTransformer`] routing numeric and categorical
//! columns of a [`mlkit_core::Table`] to specialized transformers and concatenating
//! the result into a dense `Array2<f64>` (batch) or `Vec<f64>` (single-row online).

use std::collections::BTreeSet;

use mlkit_core::{
    DataType, Field, Fit, MlError, Result, Row, Schema, Table, Transform, TransformOne,
};
use mlkit_preprocessing::{
    CategoricalImputer, FittedCategoricalImputer, FittedOneHotEncoder, FittedOrdinalEncoder,
    OneHotEncoder, OrdinalEncoder,
};
use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::pipeline::{FittedNumericPipeline, NumericPipeline};

/// Policy for columns not explicitly assigned to any transformer branch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Remainder {
    /// Drop unassigned columns (matches scikit-learn default).
    #[default]
    Drop,
    /// Pass through unassigned numeric columns unchanged (errors if an unassigned column is categorical).
    Passthrough,
}

/// Specification of a single column-transformer branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum ColumnBranch {
    Numeric {
        name: String,
        columns: Vec<String>,
        pipeline: NumericPipeline,
    },
    CategoricalOneHot {
        name: String,
        columns: Vec<String>,
        imputer: Option<CategoricalImputer>,
        encoder: OneHotEncoder,
    },
    CategoricalOrdinal {
        name: String,
        columns: Vec<String>,
        imputer: Option<CategoricalImputer>,
        encoder: OrdinalEncoder,
    },
}

/// Fitted state of a [`ColumnBranch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum FittedColumnBranch {
    Numeric {
        columns: Vec<String>,
        pipeline: FittedNumericPipeline,
    },
    CategoricalOneHot {
        columns: Vec<String>,
        imputers: Option<Vec<FittedCategoricalImputer>>,
        encoder: FittedOneHotEncoder,
    },
    CategoricalOrdinal {
        columns: Vec<String>,
        imputers: Option<Vec<FittedCategoricalImputer>>,
        encoder: FittedOrdinalEncoder,
    },
}

/// Applies separate preprocessing pipelines to named subsets of columns in a mixed-type
/// [`Table`], concatenating their outputs horizontally into an `Array2<f64>`.
///
/// Once fitted into [`FittedColumnTransformer`], it also implements [`TransformOne<Row>`],
/// allowing a single serialized pipeline to serve both batch `Table` scoring and
/// low-latency single-record online inference while validating input schemas.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ColumnTransformer {
    branches: Vec<ColumnBranch>,
    remainder: Remainder,
}

impl ColumnTransformer {
    /// Create an empty [`ColumnTransformer`] with [`Remainder::Drop`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Route numeric columns through a [`NumericPipeline`].
    pub fn numeric<S: Into<String>>(
        mut self,
        branch_name: impl Into<String>,
        columns: impl IntoIterator<Item = S>,
        pipeline: NumericPipeline,
    ) -> Self {
        self.branches.push(ColumnBranch::Numeric {
            name: branch_name.into(),
            columns: columns.into_iter().map(Into::into).collect(),
            pipeline,
        });
        self
    }

    /// Route categorical columns through an optional [`CategoricalImputer`] and [`OneHotEncoder`].
    pub fn categorical_onehot<S: Into<String>>(
        mut self,
        branch_name: impl Into<String>,
        columns: impl IntoIterator<Item = S>,
        imputer: Option<CategoricalImputer>,
        encoder: OneHotEncoder,
    ) -> Self {
        self.branches.push(ColumnBranch::CategoricalOneHot {
            name: branch_name.into(),
            columns: columns.into_iter().map(Into::into).collect(),
            imputer,
            encoder,
        });
        self
    }

    /// Route categorical columns through an optional [`CategoricalImputer`] and [`OrdinalEncoder`].
    pub fn categorical_ordinal<S: Into<String>>(
        mut self,
        branch_name: impl Into<String>,
        columns: impl IntoIterator<Item = S>,
        imputer: Option<CategoricalImputer>,
        encoder: OrdinalEncoder,
    ) -> Self {
        self.branches.push(ColumnBranch::CategoricalOrdinal {
            name: branch_name.into(),
            columns: columns.into_iter().map(Into::into).collect(),
            imputer,
            encoder,
        });
        self
    }

    /// Set how unassigned columns are handled.
    pub fn remainder(mut self, remainder: Remainder) -> Self {
        self.remainder = remainder;
        self
    }
}

/// Fitted state of [`ColumnTransformer`], preserving the required input [`Schema`]
/// and generated output feature names.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedColumnTransformer {
    required_schema: Schema,
    branches: Vec<FittedColumnBranch>,
    passthrough_columns: Vec<String>,
    output_feature_names: Vec<String>,
    n_output_features: usize,
}

impl FittedColumnTransformer {
    /// Required input columns and data types validated on every `transform` call.
    pub fn required_schema(&self) -> &Schema {
        &self.required_schema
    }

    /// Human-readable output feature names in exact matrix column order.
    pub fn output_feature_names(&self) -> &[String] {
        &self.output_feature_names
    }

    /// Number of columns in the transformed dense feature matrix.
    pub fn n_output_features(&self) -> usize {
        self.n_output_features
    }
}

impl Fit<Table> for ColumnTransformer {
    type Fitted = FittedColumnTransformer;

    fn fit(&self, x: &Table, _y: &()) -> Result<Self::Fitted> {
        if x.n_rows() == 0 {
            return Err(MlError::EmptyInput(
                "ColumnTransformer requires a non-empty Table".to_owned(),
            ));
        }
        if self.branches.is_empty() && self.remainder == Remainder::Drop {
            return Err(MlError::InvalidParameter {
                name: "branches".to_owned(),
                reason: "ColumnTransformer has no branches and Remainder::Drop".to_owned(),
            });
        }

        let mut required_fields = Vec::new();
        let mut seen_cols = BTreeSet::new();
        let mut fitted_branches = Vec::with_capacity(self.branches.len());
        let mut output_feature_names = Vec::new();

        for branch in &self.branches {
            match branch {
                ColumnBranch::Numeric {
                    name,
                    columns,
                    pipeline,
                } => {
                    if columns.is_empty() {
                        return Err(MlError::invalid_param(
                            name,
                            "numeric branch must specify at least one column",
                        ));
                    }
                    let mat = extract_float_matrix(x, columns)?;
                    for col_name in columns {
                        if seen_cols.insert(col_name.clone()) {
                            required_fields.push(Field::new(col_name.clone(), DataType::Float));
                        }
                    }
                    let fitted_pipe = pipeline.fit(&mat, &())?;
                    if fitted_pipe.n_output_features() == columns.len() {
                        for col_name in columns {
                            output_feature_names.push(format!("{name}__{col_name}"));
                        }
                    } else {
                        for idx in 0..fitted_pipe.n_output_features() {
                            output_feature_names.push(format!("{name}__f{idx}"));
                        }
                    }
                    fitted_branches.push(FittedColumnBranch::Numeric {
                        columns: columns.clone(),
                        pipeline: fitted_pipe,
                    });
                }
                ColumnBranch::CategoricalOneHot {
                    name,
                    columns,
                    imputer,
                    encoder,
                } => {
                    if columns.is_empty() {
                        return Err(MlError::invalid_param(
                            name,
                            "categorical_onehot branch must specify at least one column",
                        ));
                    }
                    let raw_cols = extract_cat_columns(x, columns)?;
                    for col_name in columns {
                        if seen_cols.insert(col_name.clone()) {
                            required_fields
                                .push(Field::new(col_name.clone(), DataType::Categorical));
                        }
                    }
                    let (fitted_imputers, imputed_storage): (
                        Option<Vec<FittedCategoricalImputer>>,
                        Vec<Vec<Option<String>>>,
                    ) = fit_transform_cat_imputers(imputer.as_ref(), &raw_cols)?;

                    let col_refs: Vec<(&str, &[Option<String>])> = columns
                        .iter()
                        .zip(&imputed_storage)
                        .map(|(n, v)| (n.as_str(), v.as_slice()))
                        .collect();
                    let fitted_enc = encoder.fit_columns(&col_refs)?;
                    output_feature_names.extend(fitted_enc.feature_names().iter().cloned());
                    fitted_branches.push(FittedColumnBranch::CategoricalOneHot {
                        columns: columns.clone(),
                        imputers: fitted_imputers,
                        encoder: fitted_enc,
                    });
                }
                ColumnBranch::CategoricalOrdinal {
                    name,
                    columns,
                    imputer,
                    encoder,
                } => {
                    if columns.is_empty() {
                        return Err(MlError::invalid_param(
                            name,
                            "categorical_ordinal branch must specify at least one column",
                        ));
                    }
                    let raw_cols = extract_cat_columns(x, columns)?;
                    for col_name in columns {
                        if seen_cols.insert(col_name.clone()) {
                            required_fields
                                .push(Field::new(col_name.clone(), DataType::Categorical));
                        }
                    }
                    let (fitted_imputers, imputed_storage) =
                        fit_transform_cat_imputers(imputer.as_ref(), &raw_cols)?;

                    let col_refs: Vec<(&str, &[Option<String>])> = columns
                        .iter()
                        .zip(&imputed_storage)
                        .map(|(n, v)| (n.as_str(), v.as_slice()))
                        .collect();
                    let fitted_enc = encoder.fit_columns(&col_refs)?;
                    for col_name in columns {
                        output_feature_names.push(format!("{name}__{col_name}"));
                    }
                    fitted_branches.push(FittedColumnBranch::CategoricalOrdinal {
                        columns: columns.clone(),
                        imputers: fitted_imputers,
                        encoder: fitted_enc,
                    });
                }
            }
        }

        let mut passthrough_columns = Vec::new();
        if self.remainder == Remainder::Passthrough {
            for field in x.schema().fields() {
                if !seen_cols.contains(&field.name) {
                    if field.dtype != DataType::Float {
                        return Err(MlError::SchemaMismatch(format!(
                            "Remainder::Passthrough cannot pass categorical column `{}` directly; assign an encoder or use Remainder::Drop",
                            field.name
                        )));
                    }
                    passthrough_columns.push(field.name.clone());
                    required_fields.push(field.clone());
                    output_feature_names.push(format!("remainder__{}", field.name));
                }
            }
        }

        let n_output_features = output_feature_names.len();
        if n_output_features == 0 {
            return Err(MlError::EmptyInput(
                "ColumnTransformer produced zero output features".to_owned(),
            ));
        }

        let required_schema = Schema::new(required_fields)?;
        Ok(FittedColumnTransformer {
            required_schema,
            branches: fitted_branches,
            passthrough_columns,
            output_feature_names,
            n_output_features,
        })
    }
}

impl Transform<Table> for FittedColumnTransformer {
    type Output = Array2<f64>;

    fn transform(&self, x: &Table) -> Result<Self::Output> {
        self.required_schema.validate_compatible(x.schema())?;
        let n_rows = x.n_rows();
        let mut blocks: Vec<Array2<f64>> = Vec::with_capacity(self.branches.len() + 1);

        for branch in &self.branches {
            let block = match branch {
                FittedColumnBranch::Numeric { columns, pipeline } => {
                    let mat = extract_float_matrix(x, columns)?;
                    pipeline.transform(&mat)?
                }
                FittedColumnBranch::CategoricalOneHot {
                    columns,
                    imputers,
                    encoder,
                } => {
                    let raw = extract_cat_columns(x, columns)?;
                    let storage = apply_cat_imputers(imputers.as_deref(), &raw);
                    let refs: Vec<(&str, &[Option<String>])> = columns
                        .iter()
                        .zip(&storage)
                        .map(|(n, v)| (n.as_str(), v.as_slice()))
                        .collect();
                    encoder.transform_columns(&refs)?
                }
                FittedColumnBranch::CategoricalOrdinal {
                    columns,
                    imputers,
                    encoder,
                } => {
                    let raw = extract_cat_columns(x, columns)?;
                    let storage = apply_cat_imputers(imputers.as_deref(), &raw);
                    let refs: Vec<(&str, &[Option<String>])> = columns
                        .iter()
                        .zip(&storage)
                        .map(|(n, v)| (n.as_str(), v.as_slice()))
                        .collect();
                    encoder.transform_columns(&refs)?
                }
            };
            blocks.push(block);
        }

        if !self.passthrough_columns.is_empty() {
            blocks.push(extract_float_matrix(x, &self.passthrough_columns)?);
        }

        let mut out = Array2::<f64>::zeros((n_rows, self.n_output_features));
        let mut col_offset = 0usize;
        for block in &blocks {
            let width = block.ncols();
            for r in 0..n_rows {
                for c in 0..width {
                    out[(r, col_offset + c)] = block[(r, c)];
                }
            }
            col_offset += width;
        }
        Ok(out)
    }
}

impl TransformOne<Row> for FittedColumnTransformer {
    type Output = Vec<f64>;

    fn transform_one(&self, row: &Row) -> Result<Self::Output> {
        let mut out = Vec::with_capacity(self.n_output_features);

        for branch in &self.branches {
            match branch {
                FittedColumnBranch::Numeric { columns, pipeline } => {
                    let mut vals = Vec::with_capacity(columns.len());
                    for col in columns {
                        vals.push(row.get_float(col)?.unwrap_or(f64::NAN));
                    }
                    out.extend(pipeline.transform_one(&vals)?);
                }
                FittedColumnBranch::CategoricalOneHot {
                    columns,
                    imputers,
                    encoder,
                } => {
                    let mut vals = Vec::with_capacity(columns.len());
                    for (i, col) in columns.iter().enumerate() {
                        let raw = row.get_categorical(col)?;
                        let resolved = match imputers {
                            Some(imps) => Some(imps[i].transform_value(raw)),
                            None => raw,
                        };
                        vals.push(resolved);
                    }
                    out.extend(encoder.transform_one_values(&vals)?);
                }
                FittedColumnBranch::CategoricalOrdinal {
                    columns,
                    imputers,
                    encoder,
                } => {
                    let mut vals = Vec::with_capacity(columns.len());
                    for (i, col) in columns.iter().enumerate() {
                        let raw = row.get_categorical(col)?;
                        let resolved = match imputers {
                            Some(imps) => Some(imps[i].transform_value(raw)),
                            None => raw,
                        };
                        vals.push(resolved);
                    }
                    out.extend(encoder.transform_one_values(&vals)?);
                }
            }
        }

        for col in &self.passthrough_columns {
            out.push(row.get_float(col)?.unwrap_or(f64::NAN));
        }

        Ok(out)
    }
}

fn extract_float_matrix(table: &Table, columns: &[String]) -> Result<Array2<f64>> {
    let n_rows = table.n_rows();
    let n_cols = columns.len();
    let mut data = vec![f64::NAN; n_rows * n_cols];
    for (c, col_name) in columns.iter().enumerate() {
        let col = table.column(col_name)?;
        let floats = col.as_float().ok_or_else(|| {
            MlError::SchemaMismatch(format!(
                "column `{col_name}` expected Float, got {:?}",
                col.dtype()
            ))
        })?;
        for (r, val) in floats.iter().enumerate() {
            data[r * n_cols + c] = val.unwrap_or(f64::NAN);
        }
    }
    Array2::from_shape_vec((n_rows, n_cols), data)
        .map_err(|e| MlError::ShapeMismatch(e.to_string()))
}

fn extract_cat_columns<'a>(
    table: &'a Table,
    columns: &[String],
) -> Result<Vec<&'a [Option<String>]>> {
    let mut out = Vec::with_capacity(columns.len());
    for col_name in columns {
        let col = table.column(col_name)?;
        let cats = col.as_categorical().ok_or_else(|| {
            MlError::SchemaMismatch(format!(
                "column `{col_name}` expected Categorical, got {:?}",
                col.dtype()
            ))
        })?;
        out.push(cats);
    }
    Ok(out)
}

type FittedCatImputersResult = (
    Option<Vec<FittedCategoricalImputer>>,
    Vec<Vec<Option<String>>>,
);

fn fit_transform_cat_imputers(
    imputer: Option<&CategoricalImputer>,
    raw_cols: &[&[Option<String>]],
) -> Result<FittedCatImputersResult> {
    match imputer {
        Some(imp) => {
            let mut fitted_list = Vec::with_capacity(raw_cols.len());
            let mut storage = Vec::with_capacity(raw_cols.len());
            for col in raw_cols {
                let fitted = imp.fit_column(col)?;
                let filled = fitted.transform_column(col).into_iter().map(Some).collect();
                fitted_list.push(fitted);
                storage.push(filled);
            }
            Ok((Some(fitted_list), storage))
        }
        None => Ok((None, raw_cols.iter().map(|c| c.to_vec()).collect())),
    }
}

fn apply_cat_imputers(
    imputers: Option<&[FittedCategoricalImputer]>,
    raw_cols: &[&[Option<String>]],
) -> Vec<Vec<Option<String>>> {
    match imputers {
        Some(imps) => imps
            .iter()
            .zip(raw_cols)
            .map(|(imp, col)| imp.transform_column(col).into_iter().map(Some).collect())
            .collect(),
        None => raw_cols.iter().map(|c| c.to_vec()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlkit_core::FitTransform;
    use mlkit_preprocessing::SimpleImputer;

    #[test]
    fn column_transformer_mixed_table_batch_and_single_row_parity() {
        let table = Table::builder()
            .opt_float_col("age", [Some(20.0), None, Some(40.0), Some(60.0)])
            .float_col("score", [1.0, 2.0, 3.0, 4.0])
            .opt_cat_col("city", [Some("JKT"), None, Some("BDG"), Some("JKT")])
            .build()
            .unwrap();

        let ct = ColumnTransformer::new()
            .numeric(
                "num",
                ["age"],
                NumericPipeline::new()
                    .imputer(SimpleImputer::mean())
                    .standard_scaler(),
            )
            .categorical_onehot(
                "cat",
                ["city"],
                Some(CategoricalImputer::most_frequent()),
                OneHotEncoder::new(),
            )
            .remainder(Remainder::Passthrough);

        let (fitted, batch) = ct.fit_transform(&table, &()).unwrap();
        assert_eq!(batch.dim(), (4, 4)); // 1 num + 2 one-hot (BDG, JKT) + 1 passthrough (score)
        assert_eq!(
            fitted.output_feature_names(),
            &["num__age", "city__BDG", "city__JKT", "remainder__score"]
        );

        // Verify exact parity between batch row and TransformOne<Row>
        for r in 0..table.n_rows() {
            let row = table.row(r).unwrap();
            let single = fitted.transform_one(&row).unwrap();
            for c in 0..batch.ncols() {
                assert!((single[c] - batch[(r, c)]).abs() < 1e-12);
            }
        }
    }
}
