"""Evaluation compatibility rules for sklearn.tree.DecisionTreeRegressor."""

from dille.rules.decorators import multi_rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.sklearn_endpoint_sets import ALL_EVALUATION_METRIC_FUNCTIONS as _ALL_EVALUATION_METRIC_FUNCTIONS
from dille.rules.evaluators.structural.evaluation_metrics import SKLEARN_REGRESSION_METRIC_CONFIG, no_invalid_evaluation_metrics
from dille.rules.evaluators.structural.scoring_metrics import SKLEARN_REGRESSION_SCORING_CONFIG, no_invalid_scoring_metric


_CONSTRUCTOR = "sklearn.tree.DecisionTreeRegressor"
_PREDICTOR_CONSTRUCTORS = {_CONSTRUCTOR}
_MODEL_SELECTION_ENDPOINTS = [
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
    endpoints=_ALL_EVALUATION_METRIC_FUNCTIONS,
    tags=["structural"],
)
def no_invalid_regression_metrics(context: RuleEvaluationContext) -> bool:
    """Metrics applied to DecisionTreeRegressor predictions must suit regression."""
    return no_invalid_evaluation_metrics(
        context, config=SKLEARN_REGRESSION_METRIC_CONFIG, predictor_constructors=_PREDICTOR_CONSTRUCTORS
    )


@multi_rule(
    rule_id="DTR-0202",
    api="sklearn.model_selection",
    endpoints=_MODEL_SELECTION_ENDPOINTS,
    tags=["structural"],
)
def no_invalid_model_selection_scoring(context: RuleEvaluationContext) -> bool:
    """DecisionTreeRegressor model selection must use regression-compatible scoring."""
    return no_invalid_scoring_metric(
        context, config=SKLEARN_REGRESSION_SCORING_CONFIG, predictor_constructors=_PREDICTOR_CONSTRUCTORS
    )
