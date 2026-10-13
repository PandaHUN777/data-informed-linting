from astroid import nodes
from collections.abc import Sequence
from numbers import Number
from typing import Any

import astroid.nodes as nodes
import numpy
from pandas.api.types import is_numeric_dtype
from scipy import stats

from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.dataframe_rule import dataframe_rule
from dille.dastroid.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.exceptions.dille_exception import DilleException
from dille.util.stats import aggregate_t_test


def no_high_uniqueness(context: RuleEvaluationContext, *, data_parameter: str, minimum_rows_threshold: int, uniqueness_threshold: float) -> bool:
    labels = context.kwargs.get(data_parameter)
    if not isinstance(labels, nodes.NodeNG):
        raise ValueError("labels must be astroid.nodes.NodeNG")
    nunique, row_count = context.property_resolver.get_properties(
        node=labels, properties=["nunique", "row_count"], with_any_column=True
    )
    uniqueness = nunique / row_count
    low_enough = row_count <= minimum_rows_threshold or uniqueness < uniqueness_threshold
    return low_enough


def no_class_imbalance(context: RuleEvaluationContext, *, data_parameter: str, max_p_value: float, max_imbalance: float) -> bool:
    has_significant_difference = no_class_imbalance_without_mitigation(
        context,
        target=data_parameter,
        max_p_value=max_p_value,
        max_imbalance_ratio=max_imbalance
    )
    uses_sample_weight = context.kwargs.get_const("sample_weight")
    uses_sample_weight = uses_sample_weight is not None
    # Evaluates whether the imbalance is properly accounted for.
    correct_balance_consideration = uses_sample_weight == has_significant_difference
    return correct_balance_consideration


def no_class_imbalance_without_mitigation(context: RuleEvaluationContext, *, target: str, max_p_value: float, max_imbalance_ratio: float) -> bool:
    target_class = target
    target_input = context.kwargs.get(target_class)
    if not isinstance(target_input, nodes.NodeNG):
        raise ValueError("target_input must be astroid.nodes.NodeNG")
    value_counts = context.property_resolver.get_property(node=target_input, property="value_counts", with_any_column=True)
    observed = list(value_counts.values)
    expected = [sum(observed) / len(observed)] * len(observed)
    _, p_value = stats.chisquare(observed, f_exp=expected)
    has_significant_difference = p_value < max_p_value
    if has_significant_difference:
        # TODO: This does not generalize to multiclass issues.
        ratio = observed[0] / observed[1]
        if ratio < 1:
            # This flips the majority and minority classes, as we don't
            # know whether the first or the second entry is either.
            ratio = 1 / ratio
        has_significant_difference = ratio >= max_imbalance_ratio
        return has_significant_difference
    return False


@dataframe_rule()
def no_missing_data(data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext) -> bool:
    # TODO: Input data must not contain NaN, infinity, or missing values. Logistic regression requires complete data.
    hasna = context.property_resolver.get_property(node=data_argument, property="hasna", column_name=column)
    return not hasna


@dataframe_rule()
def no_high_pairwise_spearman_correlation(data_argument: nodes.NodeNG, column: str, context:  RuleEvaluationContext, max_correlation_threshold: float) -> bool:
    corr = context.property_resolver.get_property(node=data_argument, property="spearman", column_name=column)
    low_enough_pairwise = all(val < max_correlation_threshold for val in corr.values)
    return low_enough_pairwise
    # TODO: Interesting follow-up, but it doesn't work with the way we currently handle upstream columns.
    # if not low_enough_pairwise:
    #     return low_enough_pairwise
    # vif_data = context.property_helper.get_property_unsafe(x, 'vif', None)
    # SOME_THRESHOLD = 5
    # low_enough_vif = all(vif_data['VIF'] < SOME_THRESHOLD)
    # return low_enough_vif


@dataframe_rule()
def no_high_pairwise_correlation(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, max_correlation: float
) -> bool:
    correlations = context.property_resolver.get_property(
        node=data_argument, property="spearman", column_name=column
    )
    return all(abs(value) <= max_correlation for value in correlations.values)


@dataframe_rule()
def no_high_cardinality(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, max_cardinality: int
) -> bool:
    unique_count = context.property_resolver.get_property(
        node=data_argument, property="nunique", column_name=column
    )
    return unique_count <= max_cardinality


@dataframe_rule()
def data_is_categorical(data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext) -> bool:
    dtype = context.property_resolver.get_property(
        node=data_argument, property="dtype", column_name=column
    )
    return not is_numeric_dtype(dtype)


@dataframe_rule()
def is_numeric_data(data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext) -> bool:
    dtype = context.property_resolver.get_property(
        node=data_argument, property="dtype", column_name=column
    )
    return is_numeric_dtype(numpy.dtype(dtype))


@dataframe_rule()
def column_property_greater_than(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext,
    property_name: str, threshold: int | float
) -> bool:
    value = context.property_resolver.get_property(
        node=data_argument, property=property_name, column_name=column
    )
    return value > threshold


@dataframe_rule()
def column_property_less_than(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext,
    property_name: str, threshold: int | float
) -> bool:
    value = context.property_resolver.get_property(
        node=data_argument, property=property_name, column_name=column
    )
    return value < threshold


@dataframe_rule()
def column_property_equals(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext,
    property_name: str, expected_value: Any
) -> bool:
    value = context.property_resolver.get_property(
        node=data_argument, property=property_name, column_name=column
    )
    return value == expected_value


def no_multiclass_support(context: RuleEvaluationContext, target: str) -> bool:
    source = context.kwargs.get(target)
    if not isinstance(source, nodes.NodeNG):
        raise ValueError(f"{target} must be an astroid node")
    unique_count = context.property_resolver.get_property(
        node=source, property="nunique", with_any_column=True
    )
    return unique_count <= 2


def no_multi_output_support(context: RuleEvaluationContext, target: str) -> bool:
    source = context.kwargs.get(target)
    if not isinstance(source, nodes.NodeNG):
        raise ValueError(f"{target} must be an astroid node")
    shape = context.property_resolver.get_property(node=source, property="shape")
    return len(shape) == 1 or shape[1] == 1


def more_than_one_label(context: RuleEvaluationContext, target: str) -> bool:
    source = context.kwargs.get(target)
    if not isinstance(source, nodes.NodeNG):
        raise ValueError(f"{target} must be an astroid node")
    unique_count = context.property_resolver.get_property(
        node=source, property="nunique", with_any_column=True
    )
    return unique_count > 1


def require_shape(context: RuleEvaluationContext, target: str | list[str], length: int) -> bool:
    targets = [target] if isinstance(target, str) else target
    for parameter in targets:
        source = context.kwargs.get(parameter)
        if not isinstance(source, nodes.NodeNG):
            raise ValueError(f"{parameter} must be an astroid node")
        shape = context.property_resolver.get_property(node=source, property="shape")
        effective_shape = tuple(size for size in shape if size != 1)
        if len(effective_shape) != length:
            return False
    return True


def require_property_greater_than(
    context: RuleEvaluationContext, target: str, property_name: str, threshold: int | float
) -> bool:
    source = context.kwargs.get(target)
    if not isinstance(source, nodes.NodeNG):
        raise ValueError(f"{target} must be an astroid node")
    value = context.property_resolver.get_property(
        node=source, property=property_name, with_any_column=True
    )
    return value > threshold


def require_property_less_than(
    context: RuleEvaluationContext, target: str, property_name: str, threshold: int | float
) -> bool:
    source = context.kwargs.get(target)
    if not isinstance(source, nodes.NodeNG):
        raise ValueError(f"{target} must be an astroid node")
    value = context.property_resolver.get_property(
        node=source, property=property_name, with_any_column=True
    )
    return value < threshold


def require_consistent_sample_size(context: RuleEvaluationContext, target: str, other_target: str) -> bool:
    data = context.kwargs.get(target)
    labels = context.kwargs.get(other_target)
    if not isinstance(data, nodes.NodeNG) or not isinstance(labels, nodes.NodeNG):
        raise ValueError("Data and label parameters must be astroid nodes")
    data_shape = context.property_resolver.get_property(node=data, property="shape")
    label_shape = context.property_resolver.get_property(node=labels, property="shape")
    return data_shape[0] == label_shape[0]


def no_high_dimensionality(context: RuleEvaluationContext, target: str, threshold: float) -> bool:
    source = context.kwargs.get(target)
    if not isinstance(source, nodes.NodeNG):
        raise ValueError(f"{target} must be an astroid node")
    columns, shape = context.property_resolver.get_properties(node=source, properties=["columns", "shape"])
    return len(columns) / shape[0] < threshold


def input_must_be_matrix(context: RuleEvaluationContext, target: str) -> bool:
    source = context.kwargs.get(target)
    if not isinstance(source, nodes.NodeNG):
        raise ValueError(f"{target} must be an astroid node")
    shape = context.property_resolver.get_property(node=source, property="shape")
    return len(shape) == 2


def require_within_integer_range(
    context: RuleEvaluationContext, argument: str, min_value: int, max_value: int
) -> bool:
    source = context.kwargs.get(argument)
    if not isinstance(source, nodes.NodeNG):
        raise ValueError(f"{argument} must be an astroid node")
    minimum, maximum = context.property_resolver.get_properties(
        node=source, properties=["min", "max"]
    )
    return minimum >= min_value and maximum <= max_value


@dataframe_rule(mn=None, mx=None)
def no_unequal_scales(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext,
    mn: Number | None, mx: Number | None, threshold: float
) -> tuple[bool, Number, Number]:
    l2_norm = context.property_resolver.get_property(
        node=data_argument, property="l2_norm", column_name=column
    )
    mn = l2_norm if mn is None else min(mn, l2_norm)
    mx = l2_norm if mx is None else max(mx, l2_norm)
    ratio = mx / mn if mn != 0 else float("inf")
    return ratio < threshold, mn, mx


@dataframe_rule(mn=None, mx=None)
def no_unequal_ranges(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext,
    mn: Number | None, mx: Number | None
) -> tuple[bool, Number, Number]:
    current_min, current_max = context.property_resolver.get_properties(
        node=data_argument, properties=["min", "max"], column_name=column
    )
    ranges_match = (mn is None or mx is None) or (current_min == mn and current_max == mx)
    mn = current_min if mn is None else min(current_min, mn)
    mx = current_max if mx is None else max(current_max, mx)
    return ranges_match, mn, mx


def _max_iqr_for_column(
    context: RuleEvaluationContext, target: nodes.NodeNG, column: str, iqr_ratio: float
) -> bool:
    minimum, maximum, q25, q75 = context.property_resolver.get_properties(
        node=target, properties=["min", "max", "q25", "q75"], column_name=column
    )
    iqr = (q75 - q25) * iqr_ratio
    return minimum >= q25 - iqr and maximum <= q75 + iqr


@dataframe_rule()
def max_iqr(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, iqr_ratio: float
) -> bool:
    return _max_iqr_for_column(context, data_argument, column, iqr_ratio)


@dataframe_rule()
def is_normally_distributed(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, max_p_value: float
) -> bool:
    normaltest = context.property_resolver.get_property(
        node=data_argument, property="normaltest", column_name=column
    )
    normal_p_value = normaltest[1]
    if normal_p_value > max_p_value:
        return False
    if _max_iqr_for_column(context, data_argument, column, iqr_ratio=1.5):
        return True

    anderson = context.property_resolver.get_property(
        node=data_argument, property="anderson", column_name=column
    )
    statistic, critical_values, significance_levels = anderson
    anderson_p_value = 1.0
    for critical_value, significance_level in zip(critical_values, significance_levels):
        if statistic < critical_value:
            break
        anderson_p_value = significance_level / 100
    return anderson_p_value <= max_p_value / 2 and normal_p_value <= max_p_value / 2


def mean_and_variance_are_similar(
    context: RuleEvaluationContext,
    target: str,
    other_methods: str | Sequence[str],
    other_target: str,
    min_p_value: float,
) -> bool:
    current = context.kwargs.get(target)
    if not isinstance(current, nodes.NodeNG):
        raise ValueError(f"{target} must be an astroid node")

    fit_call = context.call_tracer.get_last_call_of_type(context.call_node, other_methods)
    if fit_call is None:
        raise DilleException(f"Could not find any previous call matching {other_methods}")
    fit_kwargs = build_enriched_kwargs_from_call(fit_call, context.data_tracer)
    fitted_data = fit_kwargs.get(other_target)
    if not isinstance(fitted_data, nodes.NodeNG):
        raise ValueError(f"{other_target} in the fitted call must be an astroid node")

    columns = context.property_resolver.get_property(node=current, property="columns")
    fitted_columns = context.property_resolver.get_property(node=fitted_data, property="columns")
    for column in set(columns).intersection(fitted_columns):
        mean, std, shape = context.property_resolver.get_properties(
            node=current, properties=["mean", "std", "shape"], column_name=column
        )
        fit_mean, fit_std, fit_shape = context.property_resolver.get_properties(
            node=fitted_data, properties=["mean", "std", "shape"], column_name=column
        )
        _, p_value = aggregate_t_test(mean, std, shape[0], fit_mean, fit_std, fit_shape[0])
        if float(p_value) < min_p_value:
            return False
    return True


def no_unseen_classes(
    context: RuleEvaluationContext, target: str, other_methods: str | Sequence[str], other_target: str
) -> bool:
    current = context.kwargs.get(target)
    if not isinstance(current, nodes.NodeNG):
        raise ValueError(f"{target} must be an astroid node")
    fit_call = context.call_tracer.get_last_call_of_type(context.call_node, other_methods)
    if fit_call is None:
        raise DilleException(f"Could not find any previous call matching {other_methods}")
    fit_kwargs = build_enriched_kwargs_from_call(fit_call, context.data_tracer)
    fitted_labels = fit_kwargs.get(other_target)
    if not isinstance(fitted_labels, nodes.NodeNG):
        raise ValueError(f"{other_target} in the fitted call must be an astroid node")
    current_classes = context.property_resolver.get_property(
        node=current, property="unique", with_any_column=True
    )
    fitted_classes = context.property_resolver.get_property(
        node=fitted_labels, property="unique", with_any_column=True
    )
    return set(current_classes) == set(fitted_classes)
