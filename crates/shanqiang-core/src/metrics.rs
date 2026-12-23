use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

fn label_key(value: &Value) -> Result<String, String> {
    match value {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) => Ok(n.to_string()),
        Value::Bool(b) => Ok(b.to_string()),
        _ => Err("labels must be strings, numbers, or booleans".to_string()),
    }
}

pub fn evaluate(actual: &Value, predicted: &Value, positive: Option<&Value>) -> Result<Value, String> {
    let actual = actual
        .as_array()
        .ok_or_else(|| "actual must be a JSON array".to_string())?;
    let predicted = predicted
        .as_array()
        .ok_or_else(|| "predicted must be a JSON array".to_string())?;
    if actual.len() != predicted.len() {
        return Err("actual and predicted must have the same length".to_string());
    }
    if actual.is_empty() {
        return Err("actual and predicted must not be empty".to_string());
    }
    let mut matrix: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut correct = 0usize;
    for (a, p) in actual.iter().zip(predicted.iter()) {
        let ak = label_key(a)?;
        let pk = label_key(p)?;
        if ak == pk {
            correct += 1;
        }
        *matrix.entry(ak).or_default().entry(pk).or_default() += 1;
    }
    let mut confusion = Map::new();
    for (truth, preds) in &matrix {
        let mut row = Map::new();
        for (pred, n) in preds {
            row.insert(pred.clone(), json!(n));
        }
        confusion.insert(truth.clone(), Value::Object(row));
    }
    let accuracy = correct as f64 / actual.len() as f64;
    let mut out = json!({
        "n": actual.len(),
        "correct": correct,
        "accuracy": accuracy,
        "confusion": confusion,
    });
    if let Some(positive) = positive {
        let pos = label_key(positive)?;
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_ = 0usize;
        for (a, p) in actual.iter().zip(predicted.iter()) {
            let ak = label_key(a)?;
            let pk = label_key(p)?;
            match (ak == pos, pk == pos) {
                (true, true) => tp += 1,
                (false, true) => fp += 1,
                (true, false) => fn_ += 1,
                (false, false) => {}
            }
        }
        let precision = if tp + fp == 0 {
            Value::Null
        } else {
            json!(tp as f64 / (tp + fp) as f64)
        };
        let recall = if tp + fn_ == 0 {
            Value::Null
        } else {
            json!(tp as f64 / (tp + fn_) as f64)
        };
        out["positive"] = positive.clone();
        out["tp"] = json!(tp);
        out["fp"] = json!(fp);
        out["fn"] = json!(fn_);
        out["precision"] = precision;
        out["recall"] = recall;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_metrics() {
        let actual = json!(["yes", "yes", "no", "no"]);
        let predicted = json!(["yes", "no", "yes", "no"]);
        let got = evaluate(&actual, &predicted, Some(&json!("yes"))).unwrap();
        assert_eq!(got["accuracy"], json!(0.5));
        assert_eq!(got["tp"], json!(1));
        assert_eq!(got["fp"], json!(1));
        assert_eq!(got["fn"], json!(1));
        assert_eq!(got["precision"], json!(0.5));
        assert_eq!(got["recall"], json!(0.5));
    }
}
