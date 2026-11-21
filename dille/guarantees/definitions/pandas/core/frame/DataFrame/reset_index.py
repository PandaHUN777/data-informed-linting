"""
Guarantees of `DataFrame.reset_index`, which replaces the index by a default one.

NOTE: Only `drop=True` is supported, which discards the old index, so every column and row is unchanged. With
`drop=False` (the default), the old index is inserted as the first column, named after the index (or `index`, or
`level_0`). The index is not tracked, so neither the name nor the values of that column are known, and every property
raises a `GuaranteeNotImplementedError`; supporting it requires an `index_lineage` property.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

_RESET_INDEX_ENDPOINTS = get_method_endpoints(method="reset_index")


@multi_guarantee(
    guarantee_id="DF-0026",
    api_endpoints=_RESET_INDEX_ENDPOINTS,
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
def dataframe_reset_index(context: GuaranteeCalculationContext) -> Any:
    """With `drop=True`, the old index is discarded, so every column, row, and value is unchanged."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    drops_index = kwargs.get_const(keyword="drop") is True
    if not drops_index:
        raise GuaranteeNotImplementedError("reset_index guarantees only support drop=True, as the index is not tracked")
    prop = inherit_property(context, data_parameter="self")
    return prop
