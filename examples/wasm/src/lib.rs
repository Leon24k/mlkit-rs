//! Browser inference: load a JSON `Artifact` trained natively and call `predict_one`.
//!
//! ```bash
//! cargo build -p mlkit-wasm-example --target wasm32-unknown-unknown --release
//! wasm-bindgen --target web --out-dir pkg \
//!     target/wasm32-unknown-unknown/release/mlkit_wasm_example.wasm
//! ```
//!
//! ```js
//! import init, { Model } from "./pkg/mlkit_wasm_example.js";
//! await init();
//! const model = new Model(await (await fetch("model.json")).text());
//! model.predict_one(new Float64Array([0.3, 0.7, 0.1]));
//! ```

use mlkit::prelude::{Artifact, FittedHistGradientBoostingRegressor, PredictOne};
use wasm_bindgen::prelude::*;

/// A histogram GBM regressor loaded from a JSON [`Artifact`].
#[wasm_bindgen]
pub struct Model(FittedHistGradientBoostingRegressor);

#[wasm_bindgen]
impl Model {
    /// Load from `Artifact::to_json_bytes` output.
    #[wasm_bindgen(constructor)]
    pub fn new(artifact_json: &str) -> Result<Model, JsError> {
        Artifact::<FittedHistGradientBoostingRegressor>::from_json_bytes(artifact_json.as_bytes())
            .map(|a| Model(a.into_payload()))
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Predict a single row.
    pub fn predict_one(&self, row: &[f64]) -> Result<f64, JsError> {
        self.0
            .predict_one(row)
            .map_err(|e| JsError::new(&e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlkit::ndarray::Array2;
    use mlkit::prelude::{Fit, HistGradientBoostingRegressor};

    #[test]
    fn roundtrip_through_json_artifact() {
        let x = Array2::from_shape_fn((200, 3), |(i, j)| ((i * (j + 1)) % 13) as f64);
        let y = x.column(0).mapv(|v| 2.0 * v);
        let fitted = HistGradientBoostingRegressor::new()
            .max_iter(20)
            .fit(&x, &y)
            .unwrap();
        let json =
            String::from_utf8(Artifact::new(fitted.clone()).to_json_bytes().unwrap()).unwrap();
        let model = Model::new(&json).unwrap();
        let row = [5.0, 1.0, 2.0];
        assert!(
            (model.predict_one(&row).unwrap() - fitted.predict_one(&row[..]).unwrap()).abs() < 1e-9
        );
    }
}
