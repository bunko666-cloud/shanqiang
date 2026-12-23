use serde_json::{json, Map, Value};

fn finite(value: &Value, what: &str) -> Result<f64, String> {
    let n = value
        .as_f64()
        .ok_or_else(|| format!("{what} must be numeric"))?;
    if !n.is_finite() {
        return Err(format!("{what} must be finite"));
    }
    Ok(n)
}

pub fn predict(model: &Value, features: &Value) -> Result<Value, String> {
    let model = model
        .as_object()
        .ok_or_else(|| "naive bayes model must be a JSON object".to_string())?;
    let features = features
        .as_object()
        .ok_or_else(|| "features must be a JSON object".to_string())?;
    let classes = model
        .get("classes")
        .and_then(Value::as_array)
        .ok_or_else(|| "model needs a classes array".to_string())?;
    if classes.is_empty() {
        return Err("classes must not be empty".to_string());
    }
    let mut best_label = Value::Null;
    let mut best_score = f64::NEG_INFINITY;
    let mut scores = Map::new();
    for (i, class) in classes.iter().enumerate() {
        let class = class
            .as_object()
            .ok_or_else(|| format!("class {i} must be an object"))?;
        let label = class
            .get("label")
            .cloned()
            .ok_or_else(|| format!("class {i} missing label"))?;
        let prior = finite(
            class
                .get("prior")
                .ok_or_else(|| format!("class {i} missing prior"))?,
            "prior",
        )?;
        if prior <= 0.0 {
            return Err("prior must be greater than 0".to_string());
        }
        let specs = class
            .get("features")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("class {i} needs features"))?;
        if specs.is_empty() {
            return Err(format!("class {i} features must not be empty"));
        }
        let mut score = prior.ln();
        for (name, spec) in specs {
            let spec = spec
                .as_object()
                .ok_or_else(|| format!("feature {name} spec must be an object"))?;
            let mean = finite(
                spec.get("mean")
                    .ok_or_else(|| format!("feature {name} missing mean"))?,
                "mean",
            )?;
            let variance = finite(
                spec.get("variance")
                    .ok_or_else(|| format!("feature {name} missing variance"))?,
                "variance",
            )?;
            if variance <= 0.0 {
                return Err(format!("feature {name} variance must be greater than 0"));
            }
            let raw = features
                .get(name)
                .ok_or_else(|| format!("features missing {name}"))?;
            let x = finite(raw, &format!("feature {name}"))?;
            let diff = x - mean;
            score += -0.5 * (2.0 * std::f64::consts::PI * variance).ln()
                - (diff * diff) / (2.0 * variance);
        }
        let key = match &label {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        scores.insert(key, json!(score));
        if score > best_score {
            best_score = score;
            best_label = label;
        }
    }
    Ok(json!({
        "value": best_label,
        "log_score": best_score,
        "scores": scores,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_nearer_class() {
        let model = json!({
            "classes": [
                {"label": "low", "prior": 0.5, "features": {"x": {"mean": 0.0, "variance": 1.0}}},
                {"label": "high", "prior": 0.5, "features": {"x": {"mean": 5.0, "variance": 1.0}}}
            ]
        });
        let got = predict(&model, &json!({"x": 0.2})).unwrap();
        assert_eq!(got["value"], json!("low"));
        let got = predict(&model, &json!({"x": 4.8})).unwrap();
        assert_eq!(got["value"], json!("high"));
    }
}
