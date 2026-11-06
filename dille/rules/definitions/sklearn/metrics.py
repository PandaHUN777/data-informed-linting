"""Structural rules for sklearn evaluation metrics and scoring functions."""

from dille.rules.decorators import multi_rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.sklearn_endpoint_sets import ALL_EVALUATION_METRIC_FUNCTIONS, ALL_SCORING_FUNCTIONS
from dille.rules.evaluators.structural.multiple_comparisons import SKLEARN_EVALUATION_COMPARISON_CONFIG
from dille.rules.evaluators.structural.multiple_comparisons import (
    no_multiple_comparisons_with_test_data as evaluate_no_multiple_comparisons_with_test_data,
)


@multi_rule(
    rule_id="SKM-0201",
    tags=["structural", "tosem-s3", "tosem"],
    api="sklearn.metrics",
    endpoints=tuple(ALL_EVALUATION_METRIC_FUNCTIONS) + tuple(ALL_SCORING_FUNCTIONS),
)
def no_multiple_comparisons_with_test_data(context: RuleEvaluationContext) -> bool:
    """Test data should not be used to compare predictions from different models."""
    return evaluate_no_multiple_comparisons_with_test_data(context, config=SKLEARN_EVALUATION_COMPARISON_CONFIG)
