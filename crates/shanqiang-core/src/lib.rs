use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq)]
pub struct Walk {
    pub value: Value,
    pub path: Vec<String>,
    pub depth: usize,
}

fn node_object<'a>(node: &'a Value) -> Result<&'a serde_json::Map<String, Value>, String> {
    node.as_object()
        .ok_or_else(|| "each tree node must be a JSON object".to_string())
}

fn is_leaf(obj: &serde_json::Map<String, Value>) -> bool {
    obj.contains_key("leaf")
}

pub fn validate(tree: &Value) -> Result<Value, String> {
    let mut splits = 0usize;
    let mut leaves = 0usize;
    let mut max_depth = 0usize;
    validate_node(tree, 0, &mut splits, &mut leaves, &mut max_depth)?;
    Ok(json!({
        "valid": true,
        "splits": splits,
        "leaves": leaves,
        "max_depth": max_depth,
    }))
}

fn validate_node(
    node: &Value,
    depth: usize,
    splits: &mut usize,
    leaves: &mut usize,
    max_depth: &mut usize,
) -> Result<(), String> {
    if depth > 256 {
        return Err("tree deeper than 256 splits".to_string());
    }
    let obj = node_object(node)?;
    if is_leaf(obj) {
        if obj.contains_key("feature")
            || obj.contains_key("threshold")
            || obj.contains_key("left")
            || obj.contains_key("right")
        {
            return Err("a leaf node must not also be a split".to_string());
        }
        *leaves += 1;
        if depth > *max_depth {
            *max_depth = depth;
        }
        return Ok(());
    }
    let feature = obj
        .get("feature")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "a split node needs a non-empty string feature".to_string())?;
    if obj.get("threshold").and_then(Value::as_f64).is_none() {
        return Err(format!("split on {feature} needs a numeric threshold"));
    }
    let left = obj
        .get("left")
        .ok_or_else(|| format!("split on {feature} needs left"))?;
    let right = obj
        .get("right")
        .ok_or_else(|| format!("split on {feature} needs right"))?;
    *splits += 1;
    validate_node(left, depth + 1, splits, leaves, max_depth)?;
    validate_node(right, depth + 1, splits, leaves, max_depth)?;
    Ok(())
}

pub fn walk(tree: &Value, features: &Value) -> Result<Walk, String> {
    let features = features
        .as_object()
        .ok_or_else(|| "features must be a JSON object".to_string())?;
    let mut node = tree;
    let mut path = Vec::new();
    let mut depth = 0usize;
    loop {
        let obj = node_object(node)?;
        if is_leaf(obj) {
            if obj.contains_key("feature")
                || obj.contains_key("threshold")
                || obj.contains_key("left")
                || obj.contains_key("right")
            {
                return Err("a leaf node must not also be a split".to_string());
            }
            return Ok(Walk {
                value: obj.get("leaf").cloned().unwrap_or(Value::Null),
                path,
                depth,
            });
        }
        let feature = obj
            .get("feature")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "a split node needs a non-empty string feature".to_string())?;
        let threshold = obj
            .get("threshold")
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("split on {feature} needs a numeric threshold"))?;
        let left = obj
            .get("left")
            .ok_or_else(|| format!("split on {feature} needs left"))?;
        let right = obj
            .get("right")
            .ok_or_else(|| format!("split on {feature} needs right"))?;
        let raw = features
            .get(feature)
            .ok_or_else(|| format!("features missing {feature}"))?;
        let value = raw
            .as_f64()
            .ok_or_else(|| format!("feature {feature} must be numeric"))?;
        depth += 1;
        if depth > 256 {
            return Err("tree deeper than 256 splits".to_string());
        }
        if value <= threshold {
            path.push(format!("{feature}<={threshold}"));
            node = left;
        } else {
            path.push(format!("{feature}>{threshold}"));
            node = right;
        }
    }
}

pub fn predict(tree: &Value, features: &Value) -> Result<Value, String> {
    let walked = walk(tree, features)?;
    Ok(json!({
        "value": walked.value,
        "path": walked.path,
        "depth": walked.depth,
    }))
}

pub fn predict_value(tree: &Value, features: &Value) -> Result<Value, String> {
    Ok(walk(tree, features)?.value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn credit_tree() -> Value {
        json!({
            "feature": "overdue_days",
            "threshold": 30,
            "left": {
                "feature": "debt_ratio",
                "threshold": 0.4,
                "left": {"leaf": "low"},
                "right": {"leaf": "mid"}
            },
            "right": {"leaf": "high"}
        })
    }

    #[test]
    fn mid_risk_example() {
        let got = walk(&credit_tree(), &json!({"overdue_days": 12, "debt_ratio": 0.55})).unwrap();
        assert_eq!(got.value, json!("mid"));
        assert_eq!(got.path, vec!["overdue_days<=30", "debt_ratio>0.4"]);
        assert_eq!(got.depth, 2);
    }

    #[test]
    fn boundary_goes_left() {
        let got = walk(&credit_tree(), &json!({"overdue_days": 30, "debt_ratio": 0.4})).unwrap();
        assert_eq!(got.value, json!("low"));
    }

    #[test]
    fn high_risk_does_not_need_debt_ratio() {
        let got = walk(&credit_tree(), &json!({"overdue_days": 45})).unwrap();
        assert_eq!(got.value, json!("high"));
        assert_eq!(got.depth, 1);
    }

    #[test]
    fn missing_feature_errors() {
        let err = walk(&credit_tree(), &json!({"overdue_days": 12})).unwrap_err();
        assert!(err.contains("missing debt_ratio"), "{err}");
    }

    #[test]
    fn validate_counts_splits_and_leaves() {
        let got = validate(&credit_tree()).unwrap();
        assert_eq!(got["splits"], json!(2));
        assert_eq!(got["leaves"], json!(3));
        assert_eq!(got["max_depth"], json!(2));
    }

    #[test]
    fn numeric_leaf() {
        let tree = json!({
            "feature": "x",
            "threshold": 1.5,
            "left": {"leaf": 10},
            "right": {"leaf": 20.5}
        });
        assert_eq!(predict_value(&tree, &json!({"x": 1.5})).unwrap(), json!(10));
        assert_eq!(predict_value(&tree, &json!({"x": 1.6})).unwrap(), json!(20.5));
    }
}
