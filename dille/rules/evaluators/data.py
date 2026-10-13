from astroid import nodes
import logging
from collections.abc import Sequence
from numbers import Number
from typing import Any

import astroid.nodes as nodes
import numpy
from pandas.api.types import is_numeric_dtype
from scipy import stats

from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.decorators import dataframe_rule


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
