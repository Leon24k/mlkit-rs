//! Categorical encoders: [`OneHotEncoder`] and [`OrdinalEncoder`].

use std::collections::{BTreeMap, BTreeSet};

use mlkit_core::{MlError, Result};
use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Policy for handling categories encountered during `transform` that were not seen during `fit`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum HandleUnknown {
    /// Return [`MlError::UnknownCategory`].
    Error,
    /// Ignore unseen categories (all-zero row for `OneHotEncoder`, `unknown_value` for `OrdinalEncoder`).
    Ignore,
}

/// Encodes one or more categorical columns into binary one-hot numeric columns.
///
/// Categories are sorted deterministically so column ordering is reproducible across runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OneHotEncoder {
    handle_unknown: HandleUnknown,
    drop_first: bool,
    missing_token: String,
}

impl Default for OneHotEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl OneHotEncoder {
    /// Create a `OneHotEncoder` with `HandleUnknown::Ignore` and `drop_first = false`.
    pub fn new() -> Self {
        Self {
            handle_unknown: HandleUnknown::Ignore,
            drop_first: false,
            missing_token: "__mlkit_missing__".to_owned(),
        }
    }

    /// Configure behavior when an unseen category appears at inference time.
    pub fn handle_unknown(mut self, policy: HandleUnknown) -> Self {
        self.handle_unknown = policy;
        self
    }

    /// Drop the first category per column to avoid multicollinearity in linear models.
    pub fn drop_first(mut self, drop_first: bool) -> Self {
        self.drop_first = drop_first;
        self
    }

    /// Fit on a slice of `(column_name, &[Option<String>])` pairs.
    pub fn fit_columns(&self, cols: &[(&str, &[Option<String>])]) -> Result<FittedOneHotEncoder> {
        if cols.is_empty() {
            return Err(MlError::EmptyInput(
                "OneHotEncoder requires at least one column".to_owned(),
            ));
        }

        let mut col_names = Vec::with_capacity(cols.len());
        let mut categories = Vec::with_capacity(cols.len());
        let mut category_maps = Vec::with_capacity(cols.len());
        let mut output_feature_names = Vec::new();
        let mut n_output_features = 0usize;

        for &(name, values) in cols {
            if values.is_empty() {
                return Err(MlError::EmptyInput(format!(
                    "column `{name}` has zero rows"
                )));
            }
            let mut uniq = BTreeSet::new();
            for v in values {
                let tok = v.as_deref().unwrap_or(&self.missing_token);
                uniq.insert(tok.to_owned());
            }
            let cats: Vec<String> = uniq.into_iter().collect();
            let start = usize::from(self.drop_first && cats.len() > 1);
            let mut map = BTreeMap::new();
            for (idx, cat) in cats.iter().enumerate() {
                if idx >= start {
                    map.insert(cat.clone(), n_output_features);
                    output_feature_names.push(format!("{name}__{cat}"));
                    n_output_features += 1;
                } else {
                    // First dropped category maps to None (all zeros, not an error)
                    map.insert(cat.clone(), usize::MAX);
                }
            }
            col_names.push(name.to_owned());
            categories.push(cats);
            category_maps.push(map);
        }

        Ok(FittedOneHotEncoder {
            col_names,
            categories,
            category_maps,
            output_feature_names,
            n_output_features,
            handle_unknown: self.handle_unknown,
            missing_token: self.missing_token.clone(),
        })
    }
}

/// Fitted state of [`OneHotEncoder`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedOneHotEncoder {
    col_names: Vec<String>,
    categories: Vec<Vec<String>>,
    category_maps: Vec<BTreeMap<String, usize>>,
    output_feature_names: Vec<String>,
    n_output_features: usize,
    handle_unknown: HandleUnknown,
    missing_token: String,
}

impl FittedOneHotEncoder {
    /// Total number of output binary columns produced.
    pub fn n_output_features(&self) -> usize {
        self.n_output_features
    }

    /// Generated feature names (`"{col}__{category}"`) in output column order.
    pub fn feature_names(&self) -> &[String] {
        &self.output_feature_names
    }

    /// Distinct sorted categories learned for each input column.
    pub fn categories(&self) -> &[Vec<String>] {
        &self.categories
    }

    /// Transform categorical columns into a dense `(n_rows, n_output_features)` matrix.
    pub fn transform_columns(&self, cols: &[(&str, &[Option<String>])]) -> Result<Array2<f64>> {
        if cols.len() != self.col_names.len() {
            return Err(MlError::ShapeMismatch(format!(
                "OneHotEncoder expected {} columns, got {}",
                self.col_names.len(),
                cols.len()
            )));
        }
        let n_rows = cols[0].1.len();
        let mut out = Array2::<f64>::zeros((n_rows, self.n_output_features));

        for (c, &(name, values)) in cols.iter().enumerate() {
            if values.len() != n_rows {
                return Err(MlError::ShapeMismatch(format!(
                    "column `{name}` has length {}, expected {n_rows}",
                    values.len()
                )));
            }
            let map = &self.category_maps[c];
            for (r, val) in values.iter().enumerate() {
                let tok = val.as_deref().unwrap_or(&self.missing_token);
                match map.get(tok) {
                    Some(&usize::MAX) => {} // dropped baseline category -> all zeros
                    Some(&out_col) => out[(r, out_col)] = 1.0,
                    None => match self.handle_unknown {
                        HandleUnknown::Ignore => {}
                        HandleUnknown::Error => {
                            return Err(MlError::UnknownCategory {
                                column: self.col_names[c].clone(),
                                category: tok.to_owned(),
                            });
                        }
                    },
                }
            }
        }

        Ok(out)
    }

    /// Transform a single record's categorical values into a one-hot `Vec<f64>`.
    pub fn transform_one_values(&self, values: &[Option<&str>]) -> Result<Vec<f64>> {
        if values.len() != self.col_names.len() {
            return Err(MlError::ShapeMismatch(format!(
                "OneHotEncoder expected {} values, got {}",
                self.col_names.len(),
                values.len()
            )));
        }
        let mut out = vec![0.0; self.n_output_features];
        for (c, &val) in values.iter().enumerate() {
            let tok = val.unwrap_or(&self.missing_token);
            match self.category_maps[c].get(tok) {
                Some(&usize::MAX) => {}
                Some(&out_col) => out[out_col] = 1.0,
                None => match self.handle_unknown {
                    HandleUnknown::Ignore => {}
                    HandleUnknown::Error => {
                        return Err(MlError::UnknownCategory {
                            column: self.col_names[c].clone(),
                            category: tok.to_owned(),
                        });
                    }
                },
            }
        }
        Ok(out)
    }
}

/// Encodes categorical columns as integer-valued floats (`0.0, 1.0, ...`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrdinalEncoder {
    handle_unknown: HandleUnknown,
    unknown_value: f64,
    missing_token: String,
}

impl Default for OrdinalEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl OrdinalEncoder {
    /// Create an `OrdinalEncoder` mapping unknown categories to `-1.0`.
    pub fn new() -> Self {
        Self {
            handle_unknown: HandleUnknown::Ignore,
            unknown_value: -1.0,
            missing_token: "__mlkit_missing__".to_owned(),
        }
    }

    /// Configure unknown category handling.
    pub fn handle_unknown(mut self, policy: HandleUnknown) -> Self {
        self.handle_unknown = policy;
        self
    }

    /// Value emitted for unseen categories when `handle_unknown` is [`HandleUnknown::Ignore`].
    pub fn unknown_value(mut self, value: f64) -> Self {
        self.unknown_value = value;
        self
    }

    /// Fit on `(column_name, &[Option<String>])` columns.
    pub fn fit_columns(&self, cols: &[(&str, &[Option<String>])]) -> Result<FittedOrdinalEncoder> {
        if cols.is_empty() {
            return Err(MlError::EmptyInput(
                "OrdinalEncoder requires at least one column".to_owned(),
            ));
        }

        let mut col_names = Vec::with_capacity(cols.len());
        let mut category_maps = Vec::with_capacity(cols.len());
        let mut categories = Vec::with_capacity(cols.len());

        for &(name, values) in cols {
            if values.is_empty() {
                return Err(MlError::EmptyInput(format!(
                    "column `{name}` has zero rows"
                )));
            }
            let mut uniq = BTreeSet::new();
            for v in values {
                let tok = v.as_deref().unwrap_or(&self.missing_token);
                uniq.insert(tok.to_owned());
            }
            let cats: Vec<String> = uniq.into_iter().collect();
            let map: BTreeMap<String, f64> = cats
                .iter()
                .enumerate()
                .map(|(i, cat)| (cat.clone(), i as f64))
                .collect();
            col_names.push(name.to_owned());
            categories.push(cats);
            category_maps.push(map);
        }

        Ok(FittedOrdinalEncoder {
            col_names,
            categories,
            category_maps,
            handle_unknown: self.handle_unknown,
            unknown_value: self.unknown_value,
            missing_token: self.missing_token.clone(),
        })
    }
}

/// Fitted state of [`OrdinalEncoder`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedOrdinalEncoder {
    col_names: Vec<String>,
    categories: Vec<Vec<String>>,
    category_maps: Vec<BTreeMap<String, f64>>,
    handle_unknown: HandleUnknown,
    unknown_value: f64,
    missing_token: String,
}

impl FittedOrdinalEncoder {
    /// Number of encoded columns.
    pub fn n_features(&self) -> usize {
        self.col_names.len()
    }

    /// Distinct sorted categories learned per column.
    pub fn categories(&self) -> &[Vec<String>] {
        &self.categories
    }

    /// Transform categorical columns into a dense `(n_rows, n_cols)` float matrix.
    pub fn transform_columns(&self, cols: &[(&str, &[Option<String>])]) -> Result<Array2<f64>> {
        if cols.len() != self.col_names.len() {
            return Err(MlError::ShapeMismatch(format!(
                "OrdinalEncoder expected {} columns, got {}",
                self.col_names.len(),
                cols.len()
            )));
        }
        let n_rows = cols[0].1.len();
        let mut out = Array2::<f64>::zeros((n_rows, self.col_names.len()));

        for (c, &(name, values)) in cols.iter().enumerate() {
            if values.len() != n_rows {
                return Err(MlError::ShapeMismatch(format!(
                    "column `{name}` has length {}, expected {n_rows}",
                    values.len()
                )));
            }
            for (r, val) in values.iter().enumerate() {
                let tok = val.as_deref().unwrap_or(&self.missing_token);
                out[(r, c)] = match self.category_maps[c].get(tok) {
                    Some(&code) => code,
                    None => match self.handle_unknown {
                        HandleUnknown::Ignore => self.unknown_value,
                        HandleUnknown::Error => {
                            return Err(MlError::UnknownCategory {
                                column: self.col_names[c].clone(),
                                category: tok.to_owned(),
                            });
                        }
                    },
                };
            }
        }
        Ok(out)
    }

    /// Transform a single record's categorical values into ordinal codes.
    pub fn transform_one_values(&self, values: &[Option<&str>]) -> Result<Vec<f64>> {
        if values.len() != self.col_names.len() {
            return Err(MlError::ShapeMismatch(format!(
                "OrdinalEncoder expected {} values, got {}",
                self.col_names.len(),
                values.len()
            )));
        }
        let mut out = Vec::with_capacity(self.col_names.len());
        for (c, &val) in values.iter().enumerate() {
            let tok = val.unwrap_or(&self.missing_token);
            let code = match self.category_maps[c].get(tok) {
                Some(&v) => v,
                None => match self.handle_unknown {
                    HandleUnknown::Ignore => self.unknown_value,
                    HandleUnknown::Error => {
                        return Err(MlError::UnknownCategory {
                            column: self.col_names[c].clone(),
                            category: tok.to_owned(),
                        });
                    }
                },
            };
            out.push(code);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_hot_encoder_handles_unknown_and_drop_first() {
        let city = vec![
            Some("Bandung".to_owned()),
            Some("Jakarta".to_owned()),
            Some("Surabaya".to_owned()),
        ];
        let enc = OneHotEncoder::new().drop_first(true);
        let fitted = enc.fit_columns(&[("city", &city)]).unwrap();
        assert_eq!(fitted.n_output_features(), 2);
        assert_eq!(fitted.feature_names(), &["city__Jakarta", "city__Surabaya"]);

        let test_city = vec![
            Some("Bandung".to_owned()),
            Some("Jakarta".to_owned()),
            Some("Medan".to_owned()),
        ];
        let mat = fitted.transform_columns(&[("city", &test_city)]).unwrap();
        assert_eq!(mat.row(0).to_vec(), vec![0.0, 0.0]);
        assert_eq!(mat.row(1).to_vec(), vec![1.0, 0.0]);
        assert_eq!(mat.row(2).to_vec(), vec![0.0, 0.0]); // unseen ignored

        let one = fitted.transform_one_values(&[Some("Surabaya")]).unwrap();
        assert_eq!(one, vec![0.0, 1.0]);
    }

    #[test]
    fn ordinal_encoder_errors_on_unknown_when_configured() {
        let col = vec![Some("low".to_owned()), Some("high".to_owned())];
        let fitted = OrdinalEncoder::new()
            .handle_unknown(HandleUnknown::Error)
            .fit_columns(&[("tier", &col)])
            .unwrap();
        assert!(fitted.transform_one_values(&[Some("vip")]).is_err());
        assert_eq!(
            fitted.transform_one_values(&[Some("high")]).unwrap(),
            vec![0.0]
        );
    }
}
