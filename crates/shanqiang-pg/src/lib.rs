use pgrx::prelude::*;
use pgrx::JsonB;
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
