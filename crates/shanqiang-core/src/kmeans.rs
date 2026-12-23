use serde_json::{json, Value};

fn finite(value: &Value, what: &str) -> Result<f64, String> {
    let n = value
        .as_f64()
        .ok_or_else(|| format!("{what} must be numeric"))?;
    if !n.is_finite() {
        return Err(format!("{what} must be finite"));
    }
    Ok(n)
}

pub fn assign(model: &Value, features: &Value) -> Result<Value, String> {
    let model = model
        .as_object()
        .ok_or_else(|| "kmeans model must be a JSON object".to_string())?;
    let query = features
        .as_object()
        .ok_or_else(|| "features must be a JSON object".to_string())?;
    let centroids = model
        .get("centroids")
        .and_then(Value::as_array)
        .ok_or_else(|| "model needs a centroids array".to_string())?;
    if centroids.is_empty() {
        return Err("centroids must not be empty".to_string());
    }
    let mut best_id = Value::Null;
    let mut best_dist = f64::INFINITY;
    let mut distances = Vec::new();
    for (i, centroid) in centroids.iter().enumerate() {
        let centroid = centroid
            .as_object()
            .ok_or_else(|| format!("centroid {i} must be an object"))?;
        let id = centroid
            .get("id")
            .cloned()
            .ok_or_else(|| format!("centroid {i} missing id"))?;
        let feats = centroid
            .get("features")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("centroid {i} needs features"))?;
        if feats.is_empty() {
            return Err(format!("centroid {i} features must not be empty"));
        }
        let mut sum = 0.0;
        for (name, raw) in feats {
            let a = finite(raw, &format!("centroid feature {name}"))?;
            let b_raw = query
                .get(name)
                .ok_or_else(|| format!("features missing {name}"))?;
            let b = finite(b_raw, &format!("feature {name}"))?;
            let d = a - b;
            sum += d * d;
        }
        let dist = sum.sqrt();
        distances.push(json!({"id": id, "distance": dist}));
        if dist < best_dist {
            best_dist = dist;
            best_id = id;
        }
    }
    Ok(json!({
        "value": best_id,
        "distance": best_dist,
        "distances": distances,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assigns_nearest_centroid() {
        let model = json!({
            "centroids": [
                {"id": "left", "features": {"x": 0.0, "y": 0.0}},
                {"id": "right", "features": {"x": 10.0, "y": 0.0}}
            ]
        });
        let got = assign(&model, &json!({"x": 1.0, "y": 0.0})).unwrap();
        assert_eq!(got["value"], json!("left"));
        let got = assign(&model, &json!({"x": 9.0, "y": 0.0})).unwrap();
        assert_eq!(got["value"], json!("right"));
    }
}
