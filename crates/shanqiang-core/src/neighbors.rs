use serde_json::{json, Value};
use std::collections::BTreeMap;

fn finite(value: &Value, what: &str) -> Result<f64, String> {
    let n = value
        .as_f64()
        .ok_or_else(|| format!("{what} must be numeric"))?;
    if !n.is_finite() {
        return Err(format!("{what} must be finite"));
    }
    Ok(n)
}

fn distance(sample: &MapLike, query: &MapLike) -> Result<f64, String> {
    if sample.is_empty() {
        return Err("sample features must not be empty".to_string());
    }
    let mut sum = 0.0;
    for (name, raw) in sample {
        let a = finite(raw, &format!("sample feature {name}"))?;
        let b_raw = query
            .get(name)
            .ok_or_else(|| format!("features missing {name}"))?;
        let b = finite(b_raw, &format!("feature {name}"))?;
        let d = a - b;
        sum += d * d;
    }
    Ok(sum.sqrt())
}

type MapLike = serde_json::Map<String, Value>;

pub fn predict(model: &Value, features: &Value) -> Result<Value, String> {
    let model = model
        .as_object()
        .ok_or_else(|| "knn model must be a JSON object".to_string())?;
    let query = features
        .as_object()
        .ok_or_else(|| "features must be a JSON object".to_string())?;
    let k = model
        .get("k")
        .and_then(Value::as_u64)
        .ok_or_else(|| "model needs a positive integer k".to_string())? as usize;
    if k == 0 {
        return Err("k must be at least 1".to_string());
    }
    let samples = model
        .get("samples")
        .and_then(Value::as_array)
        .ok_or_else(|| "model needs a samples array".to_string())?;
    if samples.is_empty() {
        return Err("samples must not be empty".to_string());
    }
    if k > samples.len() {
        return Err("k must not exceed the number of samples".to_string());
    }
    let mut ranked = Vec::new();
    for (i, sample) in samples.iter().enumerate() {
        let sample = sample
            .as_object()
            .ok_or_else(|| format!("sample {i} must be an object"))?;
        let feats = sample
            .get("features")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("sample {i} needs features"))?;
        let label = sample
            .get("label")
            .cloned()
            .ok_or_else(|| format!("sample {i} missing label"))?;
        let dist = distance(feats, query)?;
        ranked.push((dist, i, label));
    }
    ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    let chosen = &ranked[..k];
    let mut votes: BTreeMap<String, (Value, usize)> = BTreeMap::new();
    let mut neighbors = Vec::new();
    for (dist, i, label) in chosen {
        let key = match label {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        votes
            .entry(key)
            .and_modify(|(_, n)| *n += 1)
            .or_insert((label.clone(), 1));
        neighbors.push(json!({"index": i, "distance": dist, "label": label}));
    }
    let mut best_n = 0usize;
    let mut best = Value::Null;
    for (_, (label, n)) in &votes {
        if *n > best_n {
            best_n = *n;
            best = label.clone();
        }
    }
    Ok(json!({
        "value": best,
        "k": k,
        "neighbors": neighbors,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_majority() {
        let model = json!({
            "k": 3,
            "samples": [
                {"features": {"x": 0.0}, "label": "a"},
                {"features": {"x": 0.2}, "label": "a"},
                {"features": {"x": 0.4}, "label": "b"},
                {"features": {"x": 5.0}, "label": "b"}
            ]
        });
        let got = predict(&model, &json!({"x": 0.1})).unwrap();
        assert_eq!(got["value"], json!("a"));
    }
}
