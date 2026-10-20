"""Evaluation compatibility rules for sklearn.tree.DecisionTreeRegressor."""

from dille.rules.decorators import multi_rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.structural.evaluation_metrics import (
    ALL_EVALUATION_METRIC_FUNCTIONS,
    no_invalid_regression_evaluation_metric,
    no_invalid_regression_scoring_metric,
)

CONSTRUCTOR = "sklearn.tree.DecisionTreeRegressor"
PREDICTOR_CONSTRUCTORS = {CONSTRUCTOR}
MODEL_SELECTION_ENDPOINTS = [
    "cross_val_score",
    "cross_validate",
    "GridSearchCV",
    "RandomizedSearchCV",
    "learning_curve",
    "permutation_test_score",
    "validation_curve",
]


@multi_rule(
    rule_id="DTR-0201",
    api="sklearn.metrics",
    endpoints=ALL_EVALUATION_METRIC_FUNCTIONS,
    tags=["structural"],
)
def no_invalid_evaluation_metrics(context: RuleEvaluationContext) -> bool:
    """Metrics applied to DecisionTreeRegressor predictions must suit regression."""
    return no_invalid_regression_evaluation_metric(
        context,
        predictor_constructors=PREDICTOR_CONSTRUCTORS,
    )


@multi_rule(
    rule_id="DTR-0202",
    api="sklearn.model_selection",
    endpoints=MODEL_SELECTION_ENDPOINTS,
    tags=["structural"],
)
def no_invalid_model_selection_scoring(context: RuleEvaluationContext) -> bool:
    """DecisionTreeRegressor model selection must use regression-compatible scoring."""
    return no_invalid_regression_scoring_metric(
        context,
        predictor_constructors=PREDICTOR_CONSTRUCTORS,
    )
