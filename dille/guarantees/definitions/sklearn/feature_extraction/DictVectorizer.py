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
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.indicators import (
    IndicatorColumn,
    calculate_indicator_correlations,
    calculate_indicator_property,
    count_indicator,
    get_indicator_column,
)
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs
from dille.guarantees.decorators import guarantee, multi_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property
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
    applies_to=("columns",),
)
def dict_vectorizer_columns(context: GuaranteeCalculationContext) -> list[Any]:
    """A numeric column keeps its name, and a string column becomes one indicator per value."""
    frame = _get_records_frame(context)
    layout = _get_layout(context, frame=frame)
    columns = [column.name for column in layout]
    target_columns = select_target_columns(context, columns)
    return target_columns


@guarantee(
    guarantee_id="DV-0002",
    api_endpoint=_ENDPOINT,
    applies_to=("column_count",),
)
def dict_vectorizer_column_count(context: GuaranteeCalculationContext) -> int:
    """One feature per numeric column, and one per value of each string column."""
    frame = _get_records_frame(context)
    layout = _get_layout(context, frame=frame)
    column_count = len(layout)
    return column_count


@guarantee(
    guarantee_id="DV-0003",
    api_endpoint=_ENDPOINT,
    applies_to=("row_count", "shape"),
)
def dict_vectorizer_rows(context: GuaranteeCalculationContext) -> Any:
    """Every record becomes one row."""
    frame = _get_records_frame(context)
    row_count = context.state.property_resolver.get_property(node=frame, property="row_count")
    if context.property_name == "row_count":
        return row_count
    layout = _get_layout(context, frame=frame)
    if context.target_column is None:
        shape = (row_count, len(layout))
        return shape
    # Raises a `KeyError` for columns that are not part of the result.
    get_indicator_column(layout, name=context.target_column)
    # Mirrors the `shape` shadow property, which reports the shape of the requested column.
    shape = (row_count,)
    return shape


@guarantee(
    guarantee_id="DV-0004",
    api_endpoint=_ENDPOINT,
    applies_to=("nunique", "hasna"),
)
def dict_vectorizer_feature_statistics(context: GuaranteeCalculationContext) -> Any:
    """Numeric features keep the values of their column. A string feature's indicator is set for the rows with its value."""
    frame = _get_records_frame(context)
    layout = _get_layout(context, frame=frame)
    target = get_indicator_column(layout, name=context.target_column)
    if target.kind == "passthrough":
        prop = context.state.property_resolver.get_property(
            node=frame, property=context.property_name, column_name=target.source
        )
        return prop
    row_count = context.state.property_resolver.get_property(node=frame, property="row_count")
    indicator_count = count_indicator(context, data=frame, indicator=target, row_count=row_count)
    prop = calculate_indicator_property(context, indicator_count=indicator_count, row_count=row_count, dtype=_INDICATOR_DTYPE)
    return prop


@guarantee(
    guarantee_id="DV-0005",
    api_endpoint=_ENDPOINT,
    applies_to=("spearman",),
)
def dict_vectorizer_correlation(context: GuaranteeCalculationContext) -> dict[Any, float]:
    """
    The indicators of one column are mutually exclusive, so their correlations follow from their counts. Correlations
    involving columns of different sources depend on their joint distribution, so they are only derivable when every
    feature is numeric, or when every feature is an indicator of a single column.
    """
    frame = _get_records_frame(context)
    layout = _get_layout(context, frame=frame)
    target = get_indicator_column(layout, name=context.target_column)
    row_count = context.state.property_resolver.get_property(node=frame, property="row_count")
    correlation = _calculate_correlation(context, frame=frame, layout=layout, target=target, row_count=row_count)
    return correlation


@multi_guarantee(
    guarantee_id="DV-0006",
    api_endpoints=(_ENDPOINT,),
    applies_to=INDEX_PROPERTIES,
)
def dict_vectorizer_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property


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
            # A numeric value's feature is named after its key, and scikit-learn sorts the feature names, which raises
            # a `TypeError` once integer and string names are mixed. Integer names alone do work, but such names (and
            # an `int` key in otherwise string records) are almost certainly unintended, so they are not supported.
            raise TypeError(f"DictVectorizer guarantees require string column labels, received {column!r}")
        dtype = context.state.property_resolver.get_property(node=frame, property="dtype", column_name=column)
        if is_numeric_dtype(pandas_dtype(dtype)):
            layout.append(IndicatorColumn(name=column, source=column, kind="passthrough"))
            continue
        hasna = context.state.property_resolver.get_property(node=frame, property="hasna", column_name=column)
        value_counts = get_value_counts_dict(context, node=frame, column=column)
        has_only_strings = all(isinstance(value, str) for value in value_counts)
        if hasna or not has_only_strings:
            # DictVectorizer decides per record whether a value is a string or a number. In a column that mixes strings
            # with other values (including missing values, which are floats), the strings become indicators, while the
            # other values become a numeric feature named after the column, which is 0 in the rows that hold a string.
            # E.g., `["x", nan]` yields the features `a` (`[0, nan]`) and `a=x` (`[1, 0]`). scikit-learn accepts this,
            # but the numeric feature is almost certainly unintended (e.g., missing values that were not imputed), and
            # a column that is partly indicators and partly passed through does not fit the indicator layout. Hence,
            # such columns are not supported.
            raise TypeError(f"Column {column!r} mixes strings with other values")
        for value in value_counts:
            indicator = IndicatorColumn(name=f"{column}{separator}{value}", source=column, kind="indicator", values=(value,))
            layout.append(indicator)
            has_indicators = True
    if not sorts and has_indicators:
        # With `sort=False`, scikit-learn orders the features by their first occurrence in the records. The position of
        # a string value's indicator therefore depends on the row in which the value first appears, and the row order
        # is not tracked (`value_counts` is ordered by count). The columns are exact once the row order is tracked.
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
