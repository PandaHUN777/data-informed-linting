"""
Guarantees of `DataFrame.replace`, which replaces values by other values without changing the rows or columns. The
statistics of a column follow from mapping its `value_counts` through the replacement, which is resolved from the
literal `to_replace` and `value` arguments (scalars, lists, dicts, and nested dicts).
"""

import math
from collections.abc import Callable
from typing import Any

from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.calculators.value_mapping import MAPPED_VALUE_PROPERTIES, is_missing_value, map_value_counts
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

_REPLACE_ENDPOINTS = get_method_endpoints(method="replace")
# Replacements that do not apply to a column.
_NO_REPLACEMENT = dict()


@multi_guarantee(
    guarantee_id="DF-0030",
    api_endpoints=_REPLACE_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def dataframe_replace_structure(context: GuaranteeCalculationContext) -> Any:
    """Replacing values keeps every row and column."""
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="DF-0031",
    api_endpoints=_REPLACE_ENDPOINTS,
    applies_to=MAPPED_VALUE_PROPERTIES,
)
def dataframe_replace_value_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    Maps the values of the target column through the replacement and re-aggregates the values that coincide. Missing
    values are replaced when `to_replace` contains NaN, and replacing a value by NaN makes it missing.
    """
    df_self = get_self(context)
    replacements = _get_column_replacements(context)
    function = _build_replacement_function(replacements)
    replaces_missing_values = any(is_missing_value(value) for value in replacements)
    mapped = map_value_counts(
        context, node=df_self, column=context.target_column, function=function, maps_missing_values=replaces_missing_values
    )
    prop = mapped.get_property(context.property_name)
    return prop


@multi_non_derivable_guarantee(
    guarantee_id="DF-0032",
    api_endpoints=_REPLACE_ENDPOINTS,
    applies_to=("spearman",),
    reason="Replacement changes the ranks of only the affected rows, so the result depends on how those rows pair with "
    "other columns",
)
def dataframe_replace_correlation() -> None:
    """The correlations of a column include every other column, of which any may be affected."""


@multi_guarantee(
    guarantee_id="DF-0097",
    api_endpoints=_REPLACE_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_replace_index(context: GuaranteeCalculationContext) -> Any:
    """Replacing values keeps every row with its index entry."""
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property


def _get_column_replacements(context: GuaranteeCalculationContext) -> dict[Any, Any]:
    """
    Resolves the replacements that apply to the target column, as a mapping from the replaced values to their
    replacements. These are all applied at once: a replacement is not replaced again.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    regex = kwargs.get_const(keyword="regex")
    if regex is not False:
        raise GuaranteeNotImplementedError("replace guarantees do not support regular expressions")
    has_method = not kwargs.is_default_kwarg(keyword="method") and is_given(kwargs, keyword="method")
    has_limit = not kwargs.is_default_kwarg(keyword="limit") and is_given(kwargs, keyword="limit")
    if has_method or has_limit:
        raise GuaranteeNotImplementedError("replace guarantees do not support `method` or `limit`")
    to_replace = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword="to_replace"))
    has_value = not kwargs.is_default_kwarg(keyword="value")
    value = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword="value")) if has_value else None
    column = context.target_column
    if isinstance(to_replace, dict):
        replacements = _get_dict_replacements(to_replace, value=value, has_value=has_value, column=column)
        return replacements
    if not has_value:
        # pandas then fills the values from the previous rows (deprecated), which depends on the row order.
        raise GuaranteeNotImplementedError("replace without `value` fills from neighbouring rows")
    if isinstance(value, dict):
        # A scalar or list `to_replace` with a `value` per column.
        if column not in value:
            return _NO_REPLACEMENT
        replacements = _pair_replacements(to_replace, value[column])
        return replacements
    replacements = _pair_replacements(to_replace, value)
    return replacements


def _get_dict_replacements(to_replace: dict[Any, Any], *, value: Any, has_value: bool, column: Any) -> dict[Any, Any]:
    """
    A dict `to_replace` either maps columns to nested `{old: new}` dicts or to the values to replace by `value`, or it
    maps old values to new values in every column.
    """
    is_nested = len(to_replace) > 0 and all(isinstance(item, dict) for item in to_replace.values())
    if is_nested:
        column_replacements = to_replace.get(column, _NO_REPLACEMENT)
        return column_replacements
    if has_value and value is not None:
        # `{column: old}` with a `value` that replaces it.
        if column not in to_replace:
            return _NO_REPLACEMENT
        new_value = value[column] if isinstance(value, dict) else value
        replacements = _pair_replacements(to_replace[column], new_value)
        return replacements
    if any(isinstance(item, dict) for item in to_replace.values()):
        raise GuaranteeNotImplementedError("replace guarantees do not support mixing nested and flat replacements")
    return to_replace


def _pair_replacements(to_replace: Any, value: Any) -> dict[Any, Any]:
    """Pairs a scalar or list `to_replace` with a scalar `value`, or with a list of values of the same length."""
    old_values = to_replace if isinstance(to_replace, list | tuple) else [to_replace]
    if isinstance(value, list | tuple):
        if len(value) != len(old_values):
            raise ValueError(f"Replacement lists must match in length, received {len(old_values)} and {len(value)}")
        new_values = list(value)
    else:
        new_values = [value for _ in old_values]
    replacements = dict()
    for old_value, new_value in zip(old_values, new_values):
        if isinstance(old_value, dict | list | tuple | set) or isinstance(new_value, dict | set):
            raise GuaranteeNotImplementedError("replace guarantees support only scalar replacements")
        replacements[old_value] = new_value
    return replacements


def _build_replacement_function(replacements: dict[Any, Any]) -> Callable[[Any], Any]:
    """
    Builds the function that pandas applies to every value. pandas compares by value (so `1` matches `1.0`), but does
    not match booleans with numbers. A missing value is matched by any missing `to_replace`.
    """
    missing_replacements = [new for old, new in replacements.items() if is_missing_value(old)]

    def __build_replacement_function_replace(value: Any) -> Any:
        if is_missing_value(value):
            replacement = missing_replacements[0] if len(missing_replacements) > 0 else value
            return replacement
        for old_value, new_value in replacements.items():
            if is_missing_value(old_value):
                continue
            is_same_kind = isinstance(old_value, bool) == isinstance(value, bool)
            if is_same_kind and _equals(old_value, value):
                return new_value
        return value

    return __build_replacement_function_replace


def _equals(left: Any, right: Any) -> bool:
    try:
        is_equal = bool(left == right)
    except (TypeError, ValueError):
        # Values that cannot be compared are not equal.
        return False
    if isinstance(left, float) and isinstance(right, float) and math.isnan(left):
        # NaN is handled as a missing value.
        return False
    return is_equal
