"""Checks the sklearn endpoint sets against the installed scikit-learn API, so typos and API drift are caught."""

import inspect

import pytest
import sklearn.metrics

from dille.rules.evaluators.sklearn_endpoint_sets import (
    ALL_EVALUATION_METRIC_FUNCTIONS,
    ALL_SCORING_FUNCTIONS,
    METRIC_PREDICTION_ARGUMENTS,
)


@pytest.mark.parametrize("metric", sorted(ALL_EVALUATION_METRIC_FUNCTIONS))
def test_lists_existing_sklearn_metric_function(metric: str) -> None:
    assert metric in sklearn.metrics.__all__
    assert inspect.isfunction(getattr(sklearn.metrics, metric))


@pytest.mark.parametrize("metric", sorted(ALL_EVALUATION_METRIC_FUNCTIONS))
def test_lists_metric_function_with_one_known_prediction_argument(metric: str) -> None:
    parameters = inspect.signature(getattr(sklearn.metrics, metric)).parameters
    prediction_arguments = [argument for argument in METRIC_PREDICTION_ARGUMENTS if argument in parameters]
    assert len(prediction_arguments) == 1, f"{metric} has prediction arguments {prediction_arguments}."


def test_lists_exactly_the_sklearn_scorer_names() -> None:
    assert ALL_SCORING_FUNCTIONS == frozenset(sklearn.metrics.get_scorer_names())
