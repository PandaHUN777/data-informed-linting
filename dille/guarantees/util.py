"""Helpers that guarantees use to access and present properties. Unlike calculators, they do not calculate a property."""

import math
from collections.abc import Hashable, Sequence
from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext


def select_target_columns(context: GuaranteeCalculationContext, columns: list[Any]) -> list[Any]:
    """
    Calculates the `columns` property from the columns of a result. With a target column, it mirrors the `columns`
    shadow property, which only reports the requested column, and raises a `KeyError` if that column is absent.
    """
    if context.target_column is None:
        return columns
    if context.target_column not in columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the result")
    target_columns = [context.target_column]
    return target_columns


def get_value_counts_dict(context: GuaranteeCalculationContext, *, node: nodes.NodeNG, column: Any) -> dict[Any, int]:
    """
    Returns a copy of the `value_counts` property, a dictionary from each non-missing value to its count, which the
    caller may modify without changing the cached property.
    """
    # TODO: Apparently the underlying data structure is not a dict. Please refactor that so it becomes one (#76).
    value_counts = context.state.property_resolver.get_property(node=node, property="value_counts", column_name=column)
    value_counts_dict = dict(value_counts)
    return value_counts_dict


def fill_undefined_correlations(correlations: dict[Hashable, float], *, columns: Sequence[Hashable]) -> dict[Hashable, float]:
    """
    Maps every column of a result to its correlation with the target column, given the `correlations` that are known.

    Design decision: the caller guarantees that every column without a known correlation has no variance in the result,
    because it holds no values (e.g., an all-NaN column that `DataFrame.align` adds) or a single value (e.g., a column
    that `DataFrame.reindex` fills with `fill_value`). Such a correlation is undefined, which pandas reports as NaN, so
    these columns get NaN as well. Consumers of correlations must treat NaN as undefined (see the `spearman` property),
    rather than as evidence of a weak or a strong correlation.
    """
    # TODO: Correlations that can't be derived could also be NaN, so that the derivable ones can still be checked
    # (#105).
    filled_correlations = {column: correlations.get(column, math.nan) for column in columns}
    return filled_correlations
