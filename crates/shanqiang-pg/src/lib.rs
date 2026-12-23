use pgrx::prelude::*;
use pgrx::JsonB;
use shanqiang_core::logistic;
use shanqiang_core::{predict, predict_value, validate};

::pgrx::pg_module_magic!();

fn invalid_param(fn_name: &str, msg: impl std::fmt::Display) -> ! {
    ereport!(
        PgLogLevel::ERROR,
        PgSqlErrorCode::ERRCODE_INVALID_PARAMETER_VALUE,
        format!("{fn_name}: {msg}")
    );
    unreachable!()
}

fn to_jsonb(fn_name: &str, res: Result<serde_json::Value, String>) -> JsonB {
    match res {
        Ok(v) => JsonB(v),
        Err(e) => invalid_param(fn_name, e),
    }
}

/// Apply a decided tree and return the leaf value, the path, and the depth.
#[pg_extern(immutable, parallel_safe, strict)]
fn sq_predict(tree: JsonB, features: JsonB) -> JsonB {
    to_jsonb("sq_predict", predict(&tree.0, &features.0))
}

/// Apply a decided tree and return only the leaf value.
#[pg_extern(immutable, parallel_safe, strict)]
fn sq_predict_value(tree: JsonB, features: JsonB) -> JsonB {
    to_jsonb("sq_predict_value", predict_value(&tree.0, &features.0))
}

/// Check that a tree is made of numeric splits and leaves.
#[pg_extern(immutable, parallel_safe, strict)]
fn sq_validate(tree: JsonB) -> JsonB {
    to_jsonb("sq_validate", validate(&tree.0))
}


/// Apply decided logistic-regression coefficients and return the probability.
#[pg_extern(immutable, parallel_safe, strict)]
fn sq_logistic_predict(model: JsonB, features: JsonB) -> JsonB {
    to_jsonb("sq_logistic_predict", logistic::predict(&model.0, &features.0, None))
}

/// Return only the logistic probability as double precision.
#[pg_extern(immutable, parallel_safe, strict)]
fn sq_logistic_probability(model: JsonB, features: JsonB) -> f64 {
    match logistic::score(&model.0, &features.0) {
        Ok(v) => v,
        Err(e) => invalid_param("sq_logistic_probability", e),
    }
}

/// Apply decided logistic coefficients and classify by a threshold in [0, 1].
#[pg_extern(immutable, parallel_safe, strict)]
fn sq_logistic_class(model: JsonB, features: JsonB, threshold: f64) -> JsonB {
    to_jsonb(
        "sq_logistic_class",
        logistic::predict(&model.0, &features.0, Some(threshold)),
    )
}


/// Apply a decided forest. Numeric leaves are averaged; otherwise majority vote.
#[pg_extern(immutable, parallel_safe, strict)]
fn sq_forest_predict(model: JsonB, features: JsonB) -> JsonB {
    to_jsonb("sq_forest_predict", shanqiang_core::forest::predict(&model.0, &features.0))
}

/// Apply a decided Gaussian naive Bayes model.
#[pg_extern(immutable, parallel_safe, strict)]
fn sq_bayes_predict(model: JsonB, features: JsonB) -> JsonB {
    to_jsonb("sq_bayes_predict", shanqiang_core::bayes::predict(&model.0, &features.0))
}

/// Classify by majority vote of the k nearest stored samples.
#[pg_extern(immutable, parallel_safe, strict)]
fn sq_knn_predict(model: JsonB, features: JsonB) -> JsonB {
    to_jsonb("sq_knn_predict", shanqiang_core::neighbors::predict(&model.0, &features.0))
}

/// Assign a row to the nearest stored centroid. Does not refit centroids.
#[pg_extern(immutable, parallel_safe, strict)]
fn sq_kmeans_assign(model: JsonB, features: JsonB) -> JsonB {
    to_jsonb("sq_kmeans_assign", shanqiang_core::kmeans::assign(&model.0, &features.0))
}

/// Confusion matrix and accuracy for actual and predicted label arrays.
#[pg_extern(immutable, parallel_safe, strict)]
fn sq_evaluate(actual: JsonB, predicted: JsonB) -> JsonB {
    to_jsonb("sq_evaluate", shanqiang_core::metrics::evaluate(&actual.0, &predicted.0, None))
}

/// Binary precision and recall for a chosen positive label.
#[pg_extern(immutable, parallel_safe, strict)]
fn sq_evaluate_binary(actual: JsonB, predicted: JsonB, positive: JsonB) -> JsonB {
    to_jsonb(
        "sq_evaluate_binary",
        shanqiang_core::metrics::evaluate(&actual.0, &predicted.0, Some(&positive.0)),
    )
}

extension_sql!(
    r#"
CREATE TABLE sq_model (
    model_name text PRIMARY KEY,
    algorithm text NOT NULL,
    model jsonb NOT NULL,
    CONSTRAINT sq_model_algorithm_check CHECK (
        algorithm IN ('tree', 'logistic', 'forest', 'bayes', 'knn', 'kmeans')
    )
);
"#,
    name = "sq_model_table",
    requires = [sq_model_predict],
);

/// Look up a stored model by name and apply it to one feature row.
#[pg_extern(stable, parallel_safe, strict)]
fn sq_model_predict(model_name: &str, features: JsonB) -> JsonB {
    let found = Spi::connect(|client| {
        let mut rows = client
            .select(
                "SELECT algorithm, model FROM sq_model WHERE model_name = $1",
                None,
                &[model_name.into()],
            )
            .unwrap_or_else(|e| invalid_param("sq_model_predict", e));
        if rows.is_empty() {
            return None;
        }
        let row = rows.next().unwrap();
        let algorithm = row
            .get::<String>(1)
            .unwrap_or_else(|e| invalid_param("sq_model_predict", e));
        let model = row
            .get::<JsonB>(2)
            .unwrap_or_else(|e| invalid_param("sq_model_predict", e));
        Some((algorithm, model))
    });
    let Some((algorithm, model)) = found else {
        invalid_param("sq_model_predict", format!("model not found: {model_name}"));
    };
    let Some(algorithm) = algorithm else {
        invalid_param("sq_model_predict", "algorithm is null");
    };
    let Some(model) = model else {
        invalid_param("sq_model_predict", "model is null");
    };
    let result = match algorithm.as_str() {
        "tree" => predict(&model.0, &features.0),
        "logistic" => logistic::predict(&model.0, &features.0, None),
        "forest" => shanqiang_core::forest::predict(&model.0, &features.0),
        "bayes" => shanqiang_core::bayes::predict(&model.0, &features.0),
        "knn" => shanqiang_core::neighbors::predict(&model.0, &features.0),
        "kmeans" => shanqiang_core::kmeans::assign(&model.0, &features.0),
        other => Err(format!("unknown algorithm: {other}")),
    };
    to_jsonb("sq_model_predict", result)
}

#[cfg(any(test, feature = "pg_test"))]
#[pg_schema]
mod tests {
    use pgrx::prelude::*;

    #[pg_test]
    fn sq_predict_mid() {
        let got = Spi::get_one::<JsonB>(
            "SELECT sq_predict(
                '{\"feature\":\"overdue_days\",\"threshold\":30,\"left\":{\"feature\":\"debt_ratio\",\"threshold\":0.4,\"left\":{\"leaf\":\"low\"},\"right\":{\"leaf\":\"mid\"}},\"right\":{\"leaf\":\"high\"}}'::jsonb,
                '{\"overdue_days\":12,\"debt_ratio\":0.55}'::jsonb
            )",
        )
        .unwrap()
        .unwrap();
        assert_eq!(got.0["value"], serde_json::json!("mid"));
    }
}

#[cfg(test)]
pub mod pg_test {
    pub fn setup(_options: Vec<&str>) {}
    pub fn postgresql_conf_options() -> Vec<&'static str> {
        vec![]
    }
}
