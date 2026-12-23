-- upgrade shanqiang 0.2.0 to 0.3.0

CREATE FUNCTION sq_model_predict(model_name text, features jsonb)
RETURNS jsonb
STABLE STRICT PARALLEL SAFE
LANGUAGE c
AS 'MODULE_PATHNAME', 'sq_model_predict_wrapper';

CREATE TABLE sq_model (
    model_name text PRIMARY KEY,
    algorithm text NOT NULL,
    model jsonb NOT NULL,
    CONSTRAINT sq_model_algorithm_check CHECK (
        algorithm IN ('tree', 'logistic', 'forest', 'bayes', 'knn', 'kmeans')
    )
);
