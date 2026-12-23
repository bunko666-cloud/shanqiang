use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

use crate::walk;

fn label_key(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

pub fn predict(model: &Value, features: &Value) -> Result<Value, String> {
    let obj = model
        .as_object()
        .ok_or_else(|| "forest model must be a JSON object".to_string())?;
    let trees = obj
        .get("trees")
        .and_then(Value::as_array)
        .ok_or_else(|| "forest model needs a trees array".to_string())?;
    if trees.is_empty() {
        return Err("forest must contain at least one tree".to_string());
    }
    let mut leaves = Vec::with_capacity(trees.len());
    for (i, tree) in trees.iter().enumerate() {
        let walked = walk(tree, features).map_err(|e| format!("tree {i}: {e}"))?;
        leaves.push(walked.value);
    }
    let all_numeric = leaves.iter().all(Value::is_number);
    if all_numeric {
        let mut sum = 0.0;
        for leaf in &leaves {
            sum += leaf.as_f64().unwrap();
        }
        let mean = sum / leaves.len() as f64;
        return Ok(json!({
            "value": mean,
            "method": "mean",
            "trees": leaves.len(),
            "leaves": leaves,
        }));
    }
    let mut votes: BTreeMap<String, (Value, usize)> = BTreeMap::new();
    for leaf in &leaves {
        let key = label_key(leaf);
        votes
            .entry(key)
            .and_modify(|(_, n)| *n += 1)
            .or_insert((leaf.clone(), 1));
    }
    let mut best_n = 0usize;
    let mut best: Option<Value> = None;
    let mut vote_obj = Map::new();
    for (key, (value, n)) in &votes {
        vote_obj.insert(key.clone(), json!(n));
        if *n > best_n {
            best_n = *n;
            best = Some(value.clone());
        }
    }
    Ok(json!({
        "value": best.unwrap_or(Value::Null),
        "method": "majority",
        "trees": leaves.len(),
        "votes": vote_obj,
        "leaves": leaves,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stump(feature: &str, threshold: f64, left: Value, right: Value) -> Value {
        json!({
            "feature": feature,
            "threshold": threshold,
            "left": {"leaf": left},
            "right": {"leaf": right}
        })
    }

    #[test]
    fn majority_vote() {
        let model = json!({"trees": [
            stump("x", 0.0, json!("no"), json!("yes")),
            stump("x", 1.0, json!("no"), json!("yes")),
            stump("x", 10.0, json!("no"), json!("yes"))
        ]});
        let got = predict(&model, &json!({"x": 2.0})).unwrap();
        assert_eq!(got["value"], json!("yes"));
        assert_eq!(got["method"], json!("majority"));
    }

    #[test]
    fn numeric_mean() {
        let model = json!({"trees": [
            stump("x", 0.0, json!(1.0), json!(3.0)),
            stump("x", 0.0, json!(1.0), json!(5.0))
        ]});
        let got = predict(&model, &json!({"x": 1.0})).unwrap();
        assert_eq!(got["value"], json!(4.0));
        assert_eq!(got["method"], json!("mean"));
    }
}
