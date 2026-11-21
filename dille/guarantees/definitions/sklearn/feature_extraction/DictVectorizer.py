"""
Guarantees of `sklearn.feature_extraction.DictVectorizer.fit_transform` on the records of a DataFrame
(`df.to_dict("records")`). Numeric values (including booleans) pass through as a feature named after their key, and
string values become indicators named `<key>=<value>` (with `separator`). The features are sorted by name.
"""

from typing import Any

import astroid.nodes as nodes
from pandas.api.types import is_numeric_dtype, pandas_dtype

from dille.astroid_tools.types import AstroidName
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.indicators import (
    IndicatorColumn,
    calculate_indicator_correlations,
    calculate_indicator_property,
    count_indicator,
    get_indicator_column,
)
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import get_value_counts_dict, select_target_columns

_ENDPOINT = "sklearn.feature_extraction.DictVectorizer.fit_transform"
_TO_DICT_ENDPOINTS = ("pandas.DataFrame.to_dict", "pandas.core.frame.DataFrame.to_dict")
_RECORDS_ORIENT = "records"
_INDICATOR_DTYPE = "float64"


@guarantee(
    guarantee_id="DV-0001",
    api_endpoint=_ENDPOINT,
    applies_to=("columns", "column_count", "row_count", "shape", "nunique", "hasna", "spearman"),
)
def dict_vectorizer_properties(context: GuaranteeCalculationContext) -> Any:
    """
    Numeric features keep the values of their column. A string feature's indicator is set for the rows with its value,
    and the indicators of one column are mutually exclusive. Correlations involving columns of different sources depend
    on their joint distribution, so they are only derivable for the indicators of a single column.
    """
    frame = _get_records_frame(context)
    layout = _get_layout(context, frame=frame)
    columns = [column.name for column in layout]
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    row_count = context.state.property_resolver.get_property(node=frame, property="row_count")
    if context.property_name == "row_count":
        return row_count
    if context.property_name == "shape" and context.target_column is None:
        shape = (row_count, len(columns))
        return shape
    target = get_indicator_column(layout, name=context.target_column)
    if context.property_name == "shape":
        # Mirrors the `shape` shadow property, which reports the shape of the requested column.
        shape = (row_count,)
        return shape
    if context.property_name == "spearman":
        correlation = _calculate_correlation(context, frame=frame, layout=layout, target=target, row_count=row_count)
        return correlation
    if target.kind == "passthrough":
        prop = context.state.property_resolver.get_property(
            node=frame, property=context.property_name, column_name=target.source
        )
        return prop
    indicator_count = count_indicator(context, data=frame, indicator=target, row_count=row_count)
    prop = calculate_indicator_property(context, indicator_count=indicator_count, row_count=row_count, dtype=_INDICATOR_DTYPE)
    return prop


def _get_records_frame(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    """Traces the input back to the DataFrame of which `to_dict("records")` created the records."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    records = kwargs.get_node(keyword="X")
    if isinstance(records, AstroidName):
        records = context.state.data_tracer.resolve_to_assigned_value_node(records)
    if not isinstance(records, nodes.Call):
        raise GuaranteeNotImplementedError("DictVectorizer guarantees require the records of a DataFrame")
    endpoint = context.state.call_name_resolver.resolve(records)
    if endpoint not in _TO_DICT_ENDPOINTS:
        raise GuaranteeNotImplementedError("DictVectorizer guarantees require the records of a DataFrame")
    to_dict_kwargs = context.state.node_kwarg_resolver.get(records)
    orient = to_dict_kwargs.get_const(keyword="orient")
    if orient != _RECORDS_ORIENT:
        raise GuaranteeNotImplementedError(f"DictVectorizer guarantees require records, received orient={orient!r}")
    frame = to_dict_kwargs.get_node(keyword="self")
    return frame


def _get_layout(context: GuaranteeCalculationContext, *, frame: nodes.NodeNG) -> list[IndicatorColumn]:
    constructor_kwargs = get_constructor_kwargs(context)
    separator = constructor_kwargs.get_const(keyword="separator")
    sorts = constructor_kwargs.get_const(keyword="sort")
    frame_columns = context.state.property_resolver.get_property(node=frame, property="columns")
    layout = list()
    has_indicators = False
    for column in frame_columns:
        if not isinstance(column, str):
            raise GuaranteeNotImplementedError("DictVectorizer guarantees require string column labels")
        dtype = context.state.property_resolver.get_property(node=frame, property="dtype", column_name=column)
        if is_numeric_dtype(pandas_dtype(dtype)):
            layout.append(IndicatorColumn(name=column, source=column, kind="passthrough"))
            continue
        hasna = context.state.property_resolver.get_property(node=frame, property="hasna", column_name=column)
        value_counts = get_value_counts_dict(context, node=frame, column=column)
        has_only_strings = all(isinstance(value, str) for value in value_counts)
        if hasna or not has_only_strings:
            # Missing values are floats, which DictVectorizer treats as a numeric feature named after the column.
            raise GuaranteeNotImplementedError(f"Column {column!r} mixes strings with other values")
        for value in value_counts:
            indicator = IndicatorColumn(name=f"{column}{separator}{value}", source=column, kind="indicator", values=(value,))
            layout.append(indicator)
            has_indicators = True
    if not sorts and has_indicators:
        raise GuaranteeNotImplementedError("Without sorting, the indicators are ordered by first occurrence")
    if sorts:
        layout = sorted(layout, key=lambda indicator: indicator.name)
    return layout


def _calculate_correlation(
    context: GuaranteeCalculationContext,
    *,
    frame: nodes.NodeNG,
    layout: list[IndicatorColumn],
    target: IndicatorColumn,
    row_count: int,
) -> dict[Any, float]:
    passes_everything_through = all(column.kind == "passthrough" for column in layout)
    if passes_everything_through:
        # Every feature is a numeric column, so the result holds the same columns as the frame.
        prop = context.state.property_resolver.get_property(node=frame, property="spearman", column_name=target.source)
        return prop
    sources = {column.source for column in layout}
    passes_any_through = any(column.kind == "passthrough" for column in layout)
    if len(sources) != 1 or passes_any_through:
        raise GuaranteeNotDerivableError(
            context,
            reason="Correlations between features of different columns depend on their joint distribution",
        )
    indicator_counts = {
        column.name: count_indicator(context, data=frame, indicator=column, row_count=row_count) for column in layout
    }
    correlation = calculate_indicator_correlations(indicator_counts, target=target.name, row_count=row_count)
    return correlation
