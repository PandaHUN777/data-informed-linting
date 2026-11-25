"""Checks the sklearn endpoint sets against the installed scikit-learn API, so typos and API drift are caught."""

import inspect

import pytest
import sklearn.metrics

from dille.rules.evaluators.sklearn_endpoint_sets import ALL_EVALUATION_METRIC_FUNCTIONS, ALL_SCORING_FUNCTIONS


@pytest.mark.parametrize("metric", sorted(ALL_EVALUATION_METRIC_FUNCTIONS))
def test_lists_existing_sklearn_metric_function(metric: str) -> None:
    assert metric in sklearn.metrics.__all__
    assert inspect.isfunction(getattr(sklearn.metrics, metric))


@pytest.mark.parametrize("metric", sorted(ALL_EVALUATION_METRIC_FUNCTIONS))
def test_maps_metric_function_to_its_second_parameter(metric: str) -> None:
    # The predictions follow the true values, which the multiple-comparisons evaluator relies on when it falls back
    # to the second positional argument.
    parameters = list(inspect.signature(getattr(sklearn.metrics, metric)).parameters)
    assert ALL_EVALUATION_METRIC_FUNCTIONS[metric] == parameters[1]


def test_lists_exactly_the_sklearn_scorer_names() -> None:
    assert ALL_SCORING_FUNCTIONS == frozenset(sklearn.metrics.get_scorer_names())
