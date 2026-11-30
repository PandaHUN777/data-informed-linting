"""Rules for sklearn.neighbors.KNeighborsClassifier."""

from astroid import nodes

from dille.rules.decorators import multi_rule, rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data_.data import (
    data_is_categorical,
    is_numeric_data,
    mean_and_variance_are_similar,
    no_class_imbalance_without_mitigation,
    no_high_dimensionality,
    no_missing_data,
    no_unequal_ranges,
    require_consistent_sample_size,
)
from dille.rules.evaluators.hyperparameters.hyperparameters import (
    has_expected_parameters,
    hyperparameter_is_odd,
    hyperparameter_must_be_between,
    hyperparameter_must_be_greater_than,
    no_constructor_hyperparameter_incompatibility,
    property_less_than_constructor_hyperparameter,
)

_CONSTRUCTOR = "sklearn.neighbors.KNeighborsClassifier"
_FIT = f"{_CONSTRUCTOR}.fit"


@rule(rule_id="KNC-0001", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def valid_neighbor_options(context: RuleEvaluationContext) -> bool:
    """weights, algorithm, and metric must be supported options."""
    return no_constructor_hyperparameter_incompatibility(
        context,
        {
            "weights": ["uniform", "distance"],
            "algorithm": ["auto", "ball_tree", "kd_tree", "brute"],
            "metric": [
                "braycurtis",
                "canberra",
                "chebyshev",
                "cityblock",
                "correlation",
                "cosine",
                "euclidean",
                "jensenshannon",
                "mahalanobis",
                "minkowski",
                "seuclidean",
                "sqeuclidean",
            ],
        },
    )


@rule(rule_id="KNC-0002", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def positive_minkowski_p(context: RuleEvaluationContext) -> bool:
    """Minkowski p must be greater than zero."""
    if not has_expected_parameters(context.call_node, context, {"metric": ["minkowski"]}):
        return True
    return hyperparameter_must_be_greater_than(context, "p", 0)


@rule(rule_id="KNC-0003", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def avoid_minkowski_p_one(context: RuleEvaluationContext) -> bool:
    """p=1 is equivalent to Manhattan distance."""
    return not has_expected_parameters(context.call_node, context, {"metric": ["minkowski"], "p": [1]})


@rule(rule_id="KNC-0004", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def avoid_minkowski_p_two(context: RuleEvaluationContext) -> bool:
    """p=2 is equivalent to Euclidean distance."""
    return not has_expected_parameters(context.call_node, context, {"metric": ["minkowski"], "p": [2]})


@rule(rule_id="KNC-0005", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def positive_neighbor_count(context: RuleEvaluationContext) -> bool:
    """n_neighbors must be positive."""
    return hyperparameter_must_be_greater_than(context, "n_neighbors", 0)


@rule(rule_id="KNC-0006", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def recommended_neighbor_count_range(context: RuleEvaluationContext) -> bool:
    """n_neighbors should be in the recommended range from 2 to 21."""
    return hyperparameter_must_be_between(context, "n_neighbors", (2, 21))


@rule(rule_id="KNC-0007", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def odd_neighbor_count(context: RuleEvaluationContext) -> bool:
    """An odd neighbor count avoids ties in binary classification."""
    return hyperparameter_is_odd(context, "n_neighbors")


@rule(rule_id="KNC-0101", api_endpoint=_FIT, tags=["deprecated", "data"])
def no_missing_features(context: RuleEvaluationContext) -> bool:
    """Feature values must not be missing."""
    return no_missing_data(data_parameter="X", context=context)


@rule(rule_id="KNC-0102", api_endpoint=_FIT, tags=["deprecated", "data"])
def comparable_feature_ranges(context: RuleEvaluationContext) -> bool:
    """Distance-based classification requires comparable feature ranges."""
    return no_unequal_ranges(data_parameter="X", context=context)


@rule(rule_id="KNC-0103", api_endpoint=_FIT, tags=["deprecated", "data"])
def consistent_sample_size(context: RuleEvaluationContext) -> bool:
    """Feature and target sample counts must match."""
    return require_consistent_sample_size(context, "X", "y")


@rule(rule_id="KNC-0104", api_endpoint=_FIT, tags=["deprecated", "data"])
def avoid_high_dimensionality(context: RuleEvaluationContext) -> bool:
    """A high feature-to-sample ratio reduces nearest-neighbor effectiveness."""
    return no_high_dimensionality(context, "X", 0.1)


@rule(rule_id="KNC-0105", api_endpoint=_FIT, tags=["deprecated", "data"])
def continuous_metric_requires_numeric_features(context: RuleEvaluationContext) -> bool:
    """Euclidean, Manhattan, and Minkowski metrics require numeric features."""
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if not isinstance(constructor, nodes.Call):
        raise RuntimeError("Could not resolve KNeighborsClassifier constructor")
    if not has_expected_parameters(constructor, context, {"metric": ["euclidean", "manhattan", "minkowski"]}):
        return True
    return is_numeric_data(data_parameter="X", context=context)


@rule(rule_id="KNC-0106", api_endpoint=_FIT, tags=["deprecated", "data"])
def categorical_metric_requires_categorical_features(context: RuleEvaluationContext) -> bool:
    """Hamming and Jaccard metrics require categorical features."""
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if not isinstance(constructor, nodes.Call):
        raise RuntimeError("Could not resolve KNeighborsClassifier constructor")
    if not has_expected_parameters(constructor, context, {"metric": ["hamming", "jaccard"]}):
        return True
    return data_is_categorical(data_parameter="X", context=context)


@rule(rule_id="KNC-0107", api_endpoint=_FIT, tags=["deprecated", "data"])
def no_missing_target_values(context: RuleEvaluationContext) -> bool:
    """Target labels must not be missing."""
    return no_missing_data(data_parameter="y", context=context)


@rule(rule_id="KNC-0108", api_endpoint=_FIT, tags=["deprecated", "data", "hyperparameter"])
def neighbor_count_fits_sample_count(context: RuleEvaluationContext) -> bool:
    """n_neighbors must not exceed the number of training samples."""
    return property_less_than_constructor_hyperparameter(context, "y", property_name="row_count", parameter="n_neighbors")


@rule(rule_id="KNC-0109", api_endpoint=_FIT, tags=["deprecated", "data"])
def balanced_target(context: RuleEvaluationContext) -> bool:
    """Target classes should not exceed the configured imbalance ratio."""
    has_imbalance = no_class_imbalance_without_mitigation(context, target="y", max_p_value=0.05, max_imbalance_ratio=1.1)
    return not has_imbalance


@multi_rule(
    rule_id="KNC-0201",
    api=_CONSTRUCTOR,
    endpoints=["kneighbors_graph", "kneighbors", "predict_proba", "predict", "score"],
    tags=["deprecated", "data", "structural"],
)
def fitted_and_evaluation_distributions_are_similar(context: RuleEvaluationContext) -> bool:
    """The evaluation data distribution should remain similar to the fitted data."""
    return mean_and_variance_are_similar(
        context,
        target="X",
        other_methods=[_FIT, f"{_CONSTRUCTOR}.fit_transform"],
        other_target="X",
        min_p_value=0.05,
    )
