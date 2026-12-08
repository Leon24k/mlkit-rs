//! HTTP inference service for a mixed-type `ColumnTransformer` + histogram GBM pipeline.
//!
//! ```bash
//! cargo run -p mlkit-serving-example            # trains a demo model, serves :3000
//! MLKIT_MODEL=model.mlkit cargo run -p mlkit-serving-example   # or load an artifact
//!
//! curl -s localhost:3000/predict -H 'content-type: application/json' \
//!   -d '{"rows":[{"age":34,"income":9600,"city":"Jakarta"}]}'
//! ```

use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use mlkit::prelude::*;
use serde::{Deserialize, Serialize};

type Model = FittedPipeline<FittedColumnTransformer, FittedHistGradientBoostingClassifier>;

/// One request row: column name -> number, string, or null.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Cell {
    Num(f64),
    Text(String),
    Null,
}

#[derive(Debug, Deserialize)]
struct PredictRequest {
    rows: Vec<std::collections::BTreeMap<String, Option<Cell>>>,
}

#[derive(Debug, Serialize, PartialEq)]
struct PredictResponse {
    predictions: Vec<usize>,
}

fn to_row(cells: &std::collections::BTreeMap<String, Option<Cell>>) -> Row {
    let mut row = Row::new();
    for (name, cell) in cells {
        match cell {
            Some(Cell::Num(v)) => row.insert(name.clone(), *v),
            Some(Cell::Text(s)) => row.insert(name.clone(), s.as_str()),
            Some(Cell::Null) | None => row.insert(name.clone(), None::<f64>),
        }
    }
    row
}

/// Pure handler logic (unit-testable without HTTP).
fn predict(model: &Model, req: &PredictRequest) -> Result<PredictResponse> {
    let predictions = req
        .rows
        .iter()
        .map(|cells| model.predict_one(&to_row(cells)))
        .collect::<Result<_>>()?;
    Ok(PredictResponse { predictions })
}

async fn predict_handler(
    State(model): State<Arc<Model>>,
    Json(req): Json<PredictRequest>,
) -> std::result::Result<Json<PredictResponse>, (StatusCode, String)> {
    predict(&model, &req)
        .map(Json)
        .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))
}

/// Train a small demo model so the example runs without external files.
fn demo_model() -> Result<Model> {
    let cities = ["Jakarta", "Bandung", "Surabaya"];
    let n = 300;
    let age: Vec<f64> = (0..n).map(|i| 20.0 + (i * 7 % 40) as f64).collect();
    let income: Vec<f64> = (0..n).map(|i| 3000.0 + (i * 131 % 9000) as f64).collect();
    let city: Vec<&str> = (0..n).map(|i| cities[i % 3]).collect();
    let y: Vec<usize> = (0..n)
        .map(|i| usize::from(income[i] > 6000.0 && age[i] < 50.0))
        .collect();
    let x = Table::builder()
        .float_col("age", age)
        .float_col("income", income)
        .cat_col("city", city)
        .build()?;
    let ct = ColumnTransformer::new()
        .numeric(
            "num",
            ["age", "income"],
            NumericPipeline::new().imputer(SimpleImputer::median()),
        )
        .categorical_onehot(
            "cat",
            ["city"],
            Some(CategoricalImputer::most_frequent()),
            OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore),
        );
    Pipeline::new()
        .step(ct)
        .estimator(HistGradientBoostingClassifier::new().max_iter(50))
        .fit(&x, &mlkit::ndarray::Array1::from_vec(y))
}

#[tokio::main]
async fn main() -> Result<()> {
    let model = match std::env::var("MLKIT_MODEL") {
        Ok(path) => Artifact::<Model>::load_msgpack(path)?.into_payload(),
        Err(_) => demo_model()?,
    };
    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/predict", post(predict_handler))
        .with_state(Arc::new(model));
    let listener = tokio::net::TcpListener::bind("0.0.0.0:3000").await?;
    println!("listening on http://localhost:3000");
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_json_rows_including_unknown_and_missing() {
        let model = demo_model().unwrap();
        let req: PredictRequest = serde_json_like(
            r#"{"rows":[{"age":30,"income":9000,"city":"Jakarta"},
                        {"age":60,"income":3500,"city":"Denpasar"},
                        {"age":null,"income":8000,"city":null}]}"#,
        );
        let out = predict(&model, &req).unwrap();
        assert_eq!(out.predictions.len(), 3);
        assert_eq!(out.predictions[0], 1);
        assert_eq!(out.predictions[1], 0);
        let missing_col = serde_json_like(r#"{"rows":[{"age":30}]}"#);
        assert!(predict(&model, &missing_col).is_err());
    }

    fn serde_json_like(s: &str) -> PredictRequest {
        axum::Json::<PredictRequest>::from_bytes(s.as_bytes())
            .unwrap()
            .0
    }
}
