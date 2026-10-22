"""Evaluation compatibility rules for sklearn.tree.DecisionTreeRegressor."""

from dille.rules.decorators import multi_rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.structural.evaluation_metrics import SKLEARN_REGRESSION_METRIC_CONFIG, no_invalid_evaluation_metrics
from dille.rules.evaluators.structural.scoring_metrics import SKLEARN_REGRESSION_SCORING_CONFIG, no_invalid_scoring_metric
from dille.rules.evaluators.structural.sklearn_performance_metrics import ALL_EVALUATION_METRIC_FUNCTIONS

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
def no_invalid_regression_metrics(context: RuleEvaluationContext) -> bool:
    """Metrics applied to DecisionTreeRegressor predictions must suit regression."""
    return no_invalid_evaluation_metrics(
        context, config=SKLEARN_REGRESSION_METRIC_CONFIG, predictor_constructors=PREDICTOR_CONSTRUCTORS
    )


@multi_rule(
    rule_id="DTR-0202",
    api="sklearn.model_selection",
    endpoints=MODEL_SELECTION_ENDPOINTS,
    tags=["structural"],
)
def no_invalid_model_selection_scoring(context: RuleEvaluationContext) -> bool:
    """DecisionTreeRegressor model selection must use regression-compatible scoring."""
    return no_invalid_scoring_metric(
        context, config=SKLEARN_REGRESSION_SCORING_CONFIG, predictor_constructors=PREDICTOR_CONSTRUCTORS
    )
