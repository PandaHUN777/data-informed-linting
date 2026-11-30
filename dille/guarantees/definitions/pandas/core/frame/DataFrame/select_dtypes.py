"""
Guarantees of `DataFrame.select_dtypes`, which keeps the columns whose dtype matches `include` and not `exclude`
(including dtype groups such as `"number"` or `numpy.number`). The selection is resolved by applying pandas'
`select_dtypes` to an empty frame with the same column dtypes, so it follows pandas' rules exactly.
"""

from typing import Any

import pandas

from dille.astroid_tools.static_values import resolve_static_dtype
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self, inherit_column_subset
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

_SELECT_DTYPES_ENDPOINTS = get_method_endpoints(method="select_dtypes")


@multi_guarantee(
    guarantee_id="DF-0054",
    api_endpoints=_SELECT_DTYPES_ENDPOINTS,
    applies_to=(
        "columns",
        "column_count",
        "row_count",
        "shape",
        "nunique",
        "value_counts",
        "hasna",
        "dtype",
        "spearman",
    ),
)
def dataframe_select_dtypes(context: GuaranteeCalculationContext) -> Any:
    """The selected columns are unchanged, and their correlations only include the selected columns."""
    df_self = get_self(context)
    self_columns = context.state.property_resolver.get_property(node=df_self, property="columns")
    columns = list(self_columns)
    if len(set(columns)) != len(columns):
        raise GuaranteeNotImplementedError("select_dtypes guarantees do not support duplicate column labels")
    empty_frame = pandas.DataFrame(
        {
            column: pandas.Series(
                dtype=context.state.property_resolver.get_property(node=df_self, property="dtype", column_name=column)
            )
            for column in columns
        }
    )
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    include = (
        resolve_static_dtype(context.state.data_tracer, node=kwargs.get_node(keyword="include"))
        if not kwargs.is_default_kwarg(keyword="include")
        else None
    )
    exclude = (
        resolve_static_dtype(context.state.data_tracer, node=kwargs.get_node(keyword="exclude"))
        if not kwargs.is_default_kwarg(keyword="exclude")
        else None
    )
    selected = empty_frame.select_dtypes(include=include, exclude=exclude)
    selected_columns = list(selected.columns)
    prop = inherit_column_subset(context, data=df_self, columns=selected_columns)
    return prop


@multi_guarantee(
    guarantee_id="DF-0010",
    api_endpoints=_SELECT_DTYPES_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_select_dtypes_index(context: GuaranteeCalculationContext) -> Any:
    """Selecting columns by dtype keeps every row with its index entry."""
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property
