//! End-to-end tabular ML example:
//! CSV -> Mixed-Type `Table` -> `ColumnTransformer` -> `Pipeline` -> Parallel `GridSearchCV`
//! -> Versioned `MessagePack` `Artifact` -> Single-Row Online Serving (`predict_one`).

use mlkit::prelude::*;
use ndarray::Array1;

fn main() -> Result<()> {
    let csv = "\
age,income,city,tier,approved
24,4200,Jakarta,standard,0
31,8500,Jakarta,gold,1
NA,6200,Bandung,gold,1
45,3900,Surabaya,standard,0
29,9800,Jakarta,gold,1
52,4100,Bandung,standard,0
36,11200,Surabaya,gold,1
23,3500,,standard,0
41,9400,Jakarta,gold,1
28,5100,Bandung,standard,0
33,10500,Jakarta,gold,1
48,4300,Surabaya,standard,0
39,8900,Bandung,gold,1
26,3800,Jakarta,standard,0
35,12000,Jakarta,gold,1
50,4500,Surabaya,standard,0";

    let raw = Table::from_csv_str(csv)?;
    let (features, target_col) = raw.split_column("approved")?;
    let y = Array1::from_vec(
        target_col
            .as_float()
            .expect("numeric target")
            .iter()
            .map(|v| v.unwrap_or(0.0) as usize)
            .collect(),
    );

    println!(
        "Loaded table: {} rows x {} features",
        features.n_rows(),
        features.n_cols()
    );

    let splits = StratifiedKFold::new(4).shuffle(true).seed(42).split(&y)?;

    // Tune LogisticRegression C + GradientBoosting via GridSearchCV on the raw mixed-type Table
    let search = GridSearchCV::new(|&c: &f64| {
        let ct = ColumnTransformer::new()
            .numeric(
                "num",
                ["age", "income"],
                NumericPipeline::new()
                    .imputer(SimpleImputer::median())
                    .standard_scaler(),
            )
            .categorical_onehot(
                "cat",
                ["city", "tier"],
                Some(CategoricalImputer::most_frequent()),
                OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore),
            );

        Pipeline::new()
            .step(ct)
            .estimator(LogisticRegression::new().c(c))
    })
    .param_grid(vec![0.1, 1.0, 5.0, 10.0])
    .refit(true);

    let res = search.fit(&features, &y, &splits, |yt, yp| {
        ClassificationMetric::Accuracy.score(yt, yp)
    })?;

    println!(
        "Best C = {}, 4-fold CV Accuracy = {:.2}%",
        res.best_params,
        res.best_score * 100.0
    );

    let fitted = res.best_estimator.expect("refitted pipeline");

    // Serialize into a self-contained versioned MessagePack artifact
    let bytes = Artifact::new(fitted)
        .with_meta("model", "credit-approval-v1")
        .with_meta("cv_accuracy", format!("{:.4}", res.best_score))
        .to_msgpack_bytes()?;
    println!("Serialized versioned artifact size: {} bytes", bytes.len());

    // Reload and run zero-boilerplate single-record online inference
    let loaded =
        Artifact::<FittedPipeline<FittedColumnTransformer, FittedLogisticRegression>>::from_msgpack_bytes(&bytes)?
            .into_payload();

    let incoming_request = Row::new()
        .with("age", 34.0)
        .with("income", 9_600.0)
        .with("city", "Denpasar") // unseen category gracefully ignored
        .with("tier", "gold");

    let prediction = loaded.predict_one(&incoming_request)?;
    println!("Online predict_one result for incoming record: approved={prediction}");

    Ok(())
}
