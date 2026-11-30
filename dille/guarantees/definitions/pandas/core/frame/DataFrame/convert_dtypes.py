"""
Guarantees of `DataFrame.convert_dtypes`, which converts every column to the best nullable dtype (e.g., a float column
with integral values to `Int64`). Only the dtype changes: missing values become `pandas.NA`, which is still missing.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.calculators.value_mapping import apply_series_operation
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self

_CONVERT_DTYPES_ENDPOINTS = get_method_endpoints(method="convert_dtypes")
_CONVERSION_OPTIONS = (
    "infer_objects",
    "convert_string",
    "convert_integer",
    "convert_boolean",
    "convert_floating",
    "dtype_backend",
)


@multi_guarantee(
    guarantee_id="DF-0039",
    api_endpoints=_CONVERT_DTYPES_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape", "hasna", "spearman"),
)
def dataframe_convert_dtypes_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    """
    The values are unchanged (`NaN` becomes `pandas.NA`), so the structure, missingness, and ranks are too. Unlike
    `astype` (see DF-0038), which can merge values (e.g., by truncating floats to integers), `convert_dtypes` is
    lossless by construction: it only picks a dtype that represents every value exactly (e.g., `Int64` only if every
    float is integral). The `spearman` property converts every column to numbers (or label-encodes it in sorted order),
    which gives the same ranks before and after the conversion.
    """
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="DF-0040",
    api_endpoints=_CONVERT_DTYPES_ENDPOINTS,
    applies_to=("value_counts", "nunique", "dtype"),
)
def dataframe_convert_dtypes_retyped_values(context: GuaranteeCalculationContext) -> Any:
    """
    The `value_counts` keys are retyped to the inferred dtype (e.g., `1.0` becomes `1` for `Int64`). pandas infers the
    dtype from the set of values, so converting the distinct values gives the same dtype as converting the column.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    options = {option: kwargs.get_const(keyword=option) for option in _CONVERSION_OPTIONS}
    df_self = get_self(context)
    result = apply_series_operation(
        context, node=df_self, column=context.target_column, operation=lambda series: series.convert_dtypes(**options)
    )
    if context.property_name == "dtype":
        dtype_name = result.dtype
        return dtype_name
    prop = result.mapped.get_property(context.property_name)
    return prop


@multi_guarantee(
    guarantee_id="DF-0082",
    api_endpoints=_CONVERT_DTYPES_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_convert_dtypes_index(context: GuaranteeCalculationContext) -> Any:
    """Converting columns to other dtypes keeps every row with its index entry."""
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property
