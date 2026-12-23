use serde_json::{json, Map, Value};

fn as_object<'a>(value: &'a Value, what: &str) -> Result<&'a Map<String, Value>, String> {
    value
        .as_object()
        .ok_or_else(|| format!("{what} must be a JSON object"))
}

fn finite_number(value: &Value, what: &str) -> Result<f64, String> {
    let n = value
        .as_f64()
        .ok_or_else(|| format!("{what} must be numeric"))?;
    if !n.is_finite() {
        return Err(format!("{what} must be finite"));
    }
    Ok(n)
}

pub fn score(model: &Value, features: &Value) -> Result<f64, String> {
    let model = as_object(model, "model")?;
    let features = as_object(features, "features")?;
    let intercept = finite_number(
        model.get("intercept").ok_or("model missing intercept")?,
        "intercept",
    )?;
    let coefficients = as_object(
        model
            .get("coefficients")
            .ok_or("model missing coefficients")?,
        "coefficients",
    )?;
    if coefficients.is_empty() {
        return Err("coefficients must not be empty".to_string());
    }
    let mut z = intercept;
    for (name, coef) in coefficients {
        let coef = finite_number(coef, &format!("coefficient {name}"))?;
        let raw = features
            .get(name)
            .ok_or_else(|| format!("features missing {name}"))?;
        let x = finite_number(raw, &format!("feature {name}"))?;
        z += coef * x;
    }
    if !z.is_finite() {
        return Err("linear score is not finite".to_string());
    }
    let p = if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    };
    Ok(p)
}

pub fn predict(model: &Value, features: &Value, threshold: Option<f64>) -> Result<Value, String> {
    let p = score(model, features)?;
    let mut out = json!({ "probability": p });
    if let Some(threshold) = threshold {
        if !(0.0..=1.0).contains(&threshold) {
            return Err("threshold must be between 0 and 1".to_string());
        }
        out["threshold"] = json!(threshold);
        out["class"] = json!(if p >= threshold { 1 } else { 0 });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Value {
        json!({"intercept": -2.0, "coefficients": {"overdue_days": 0.04, "debt_ratio": 1.5}})
    }

    #[test]
    fn known_probability() {
        // z = -2 + 0.04*12 + 1.5*0.55 = -0.695
        let p = score(&model(), &json!({"overdue_days": 12, "debt_ratio": 0.55})).unwrap();
        let expected = 1.0 / (1.0 + (0.695_f64).exp());
        assert!((p - expected).abs() < 1e-12, "{p} vs {expected}");
    }

    #[test]
    fn zero_score_is_half() {
        let p = score(
            &json!({"intercept": 0.0, "coefficients": {"x": 0.0}}),
            &json!({"x": 3.0}),
        )
        .unwrap();
        assert!((p - 0.5).abs() < 1e-15);
    }

    #[test]
    fn missing_feature_errors() {
        let err = score(&model(), &json!({"overdue_days": 12})).unwrap_err();
        assert!(err.contains("missing debt_ratio"), "{err}");
    }

    #[test]
    fn threshold_classifies() {
        let out = predict(
            &model(),
            &json!({"overdue_days": 12, "debt_ratio": 0.55}),
            Some(0.5),
        )
        .unwrap();
        assert_eq!(out["class"], json!(0));
    }

    #[test]
    fn bad_threshold_errors() {
        let err = predict(&model(), &json!({"overdue_days": 12, "debt_ratio": 0.55}), Some(1.2))
            .unwrap_err();
        assert!(err.contains("threshold"), "{err}");
    }
}
