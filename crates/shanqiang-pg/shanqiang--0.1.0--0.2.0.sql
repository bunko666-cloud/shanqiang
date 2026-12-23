-- upgrade shanqiang 0.1.0 to 0.2.0

/* <begin connected objects> */
-- crates/shanqiang-pg/src/lib.rs:75
-- shanqiang::sq_bayes_predict
CREATE  FUNCTION "sq_bayes_predict"(
	"model" jsonb, /* JsonB */
	"features" jsonb /* JsonB */
) RETURNS jsonb /* JsonB */
IMMUTABLE STRICT PARALLEL SAFE
LANGUAGE c /* Rust */
AS 'MODULE_PATHNAME', 'sq_bayes_predict_wrapper';
/* </end connected objects> */

/* <begin connected objects> */
-- crates/shanqiang-pg/src/lib.rs:93
-- shanqiang::sq_evaluate
CREATE  FUNCTION "sq_evaluate"(
	"actual" jsonb, /* JsonB */
	"predicted" jsonb /* JsonB */
) RETURNS jsonb /* JsonB */
IMMUTABLE STRICT PARALLEL SAFE
LANGUAGE c /* Rust */
AS 'MODULE_PATHNAME', 'sq_evaluate_wrapper';
/* </end connected objects> */

/* <begin connected objects> */
-- crates/shanqiang-pg/src/lib.rs:99
-- shanqiang::sq_evaluate_binary
CREATE  FUNCTION "sq_evaluate_binary"(
	"actual" jsonb, /* JsonB */
	"predicted" jsonb, /* JsonB */
	"positive" jsonb /* JsonB */
) RETURNS jsonb /* JsonB */
IMMUTABLE STRICT PARALLEL SAFE
LANGUAGE c /* Rust */
AS 'MODULE_PATHNAME', 'sq_evaluate_binary_wrapper';
/* </end connected objects> */

/* <begin connected objects> */
-- crates/shanqiang-pg/src/lib.rs:69
-- shanqiang::sq_forest_predict
CREATE  FUNCTION "sq_forest_predict"(
	"model" jsonb, /* JsonB */
	"features" jsonb /* JsonB */
) RETURNS jsonb /* JsonB */
IMMUTABLE STRICT PARALLEL SAFE
LANGUAGE c /* Rust */
AS 'MODULE_PATHNAME', 'sq_forest_predict_wrapper';
/* </end connected objects> */

/* <begin connected objects> */
-- crates/shanqiang-pg/src/lib.rs:87
-- shanqiang::sq_kmeans_assign
CREATE  FUNCTION "sq_kmeans_assign"(
	"model" jsonb, /* JsonB */
	"features" jsonb /* JsonB */
) RETURNS jsonb /* JsonB */
IMMUTABLE STRICT PARALLEL SAFE
LANGUAGE c /* Rust */
AS 'MODULE_PATHNAME', 'sq_kmeans_assign_wrapper';
/* </end connected objects> */

/* <begin connected objects> */
-- crates/shanqiang-pg/src/lib.rs:81
-- shanqiang::sq_knn_predict
CREATE  FUNCTION "sq_knn_predict"(
	"model" jsonb, /* JsonB */
	"features" jsonb /* JsonB */
) RETURNS jsonb /* JsonB */
IMMUTABLE STRICT PARALLEL SAFE
LANGUAGE c /* Rust */
AS 'MODULE_PATHNAME', 'sq_knn_predict_wrapper';
/* </end connected objects> */

/* <begin connected objects> */
-- crates/shanqiang-pg/src/lib.rs:59
-- shanqiang::sq_logistic_class
CREATE  FUNCTION "sq_logistic_class"(
	"model" jsonb, /* JsonB */
	"features" jsonb, /* JsonB */
	"threshold" double precision /* f64 */
) RETURNS jsonb /* JsonB */
IMMUTABLE STRICT PARALLEL SAFE
LANGUAGE c /* Rust */
AS 'MODULE_PATHNAME', 'sq_logistic_class_wrapper';
/* </end connected objects> */

/* <begin connected objects> */
-- crates/shanqiang-pg/src/lib.rs:44
-- shanqiang::sq_logistic_predict
CREATE  FUNCTION "sq_logistic_predict"(
	"model" jsonb, /* JsonB */
	"features" jsonb /* JsonB */
) RETURNS jsonb /* JsonB */
IMMUTABLE STRICT PARALLEL SAFE
LANGUAGE c /* Rust */
AS 'MODULE_PATHNAME', 'sq_logistic_predict_wrapper';
/* </end connected objects> */

/* <begin connected objects> */
-- crates/shanqiang-pg/src/lib.rs:50
-- shanqiang::sq_logistic_probability
CREATE  FUNCTION "sq_logistic_probability"(
	"model" jsonb, /* JsonB */
	"features" jsonb /* JsonB */
) RETURNS double precision /* f64 */
IMMUTABLE STRICT PARALLEL SAFE
LANGUAGE c /* Rust */
AS 'MODULE_PATHNAME', 'sq_logistic_probability_wrapper';
/* </end connected objects> */
