"""
Guarantees of `DataFrame.sample`, which draws a random sample of rows (or of columns with `axis=1`).

Design decision (sampling): the full set of columns and all of their statistics are propagated as if nothing was
sampled, although this does not hold at runtime. A sample may contain any value of its input (including its missing
values and correlated features), so the classifier remains at risk. The structure is the exception: `row_count`,
`column_count`, and `shape` only follow from the input's `row_count` and `column_count` and from explicit `n` or `frac`
arguments, never from `columns`. Consequently, `len(columns)` can differ from `column_count` (when sampling columns), and
`nunique` can exceed `row_count`. Computed sample sizes (e.g., derived from the data) are not resolved yet and raise a
`NotImplementedError`.
"""

from typing import Any

from dille.astroid_tools.kwargs.util import argument_equals, is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, INDEX_PROPERTIES, Unknown
from dille.guarantees.calculators.index_lineage_helpers import (
    fresh_index_property,
    inherit_index_property,
    subset_index_property,
)
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import (
    get_dataframe_axis,
    get_method_endpoints,
    get_self,
    ignores_index,
)

_SAMPLE_ENDPOINTS = get_method_endpoints(method="sample")
_STRUCTURE_PROPERTIES = ("row_count", "column_count", "shape")
# pandas draws a single row (or column) when neither `n` nor `frac` is given.
_DEFAULT_SAMPLE_SIZE = 1


@multi_guarantee(
    guarantee_id="DF-0033",
    api_endpoints=_SAMPLE_ENDPOINTS,
    applies_to=("columns", "nunique", "value_counts", "hasna", "spearman"),
)
def dataframe_sample_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (sampling): `columns` is the full set of input columns, also when columns are sampled, and every
    statistic is inherited as if nothing was sampled. `len(columns)` can therefore differ from `column_count`, and
    `nunique` can exceed `row_count`.
    """
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="DF-0034",
    api_endpoints=_SAMPLE_ENDPOINTS,
    applies_to=_STRUCTURE_PROPERTIES,
)
def dataframe_sample_structure(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (sampling): the structure is the exception to propagating the input as is. It follows from the
    input's `row_count` and `column_count` and from `n` (or `round(frac * length)`) along `axis`, never from `columns`.
    """
    df_self = get_self(context)
    row_count, column_count = context.state.property_resolver.get_properties(
        node=df_self, properties=["row_count", "column_count"]
    )
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    axis = get_dataframe_axis(kwargs)
    sampled_length = row_count if axis == 0 else column_count
    sample_size = _get_sample_size(context, length=sampled_length)
    if axis == 0:
        row_count = sample_size
    else:
        column_count = sample_size
    match context.property_name:
        case "row_count":
            prop = row_count
        case "column_count":
            prop = column_count
        case _ if context.target_column is None:
            prop = (row_count, column_count)
        case _:
            # Mirrors the `shape` shadow property, which reports the shape of the requested column.
            prop = (row_count,)
    return prop


@multi_guarantee(
    guarantee_id="DF-0099",
    api_endpoints=_SAMPLE_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_sample_index(context: GuaranteeCalculationContext) -> Any:
    """
    `ignore_index` replaces the index by a default index, along either axis. Otherwise, sampling columns (`axis=1`) keeps
    every row. Sampling rows without replacement keeps a subset of them, whereas sampling with replacement can repeat
    rows and their index entries, which makes the index unknown; the name of the index is kept either way.
    `index_lineage` is structural, like `row_count`, so the sampling design decision (propagating statistics as if
    nothing was sampled) does not apply to it.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df_self = get_self(context)
    if ignores_index(kwargs):
        index_property = fresh_index_property(context)
        return index_property
    if get_dataframe_axis(kwargs) == 1:
        index_property = inherit_index_property(context, data=df_self)
        return index_property
    replaces = not argument_equals(kwargs, keyword="replace", expected=False)
    if replaces and context.property_name == INDEX_LINEAGE:
        lineage = Unknown()
        return lineage
    index_property = subset_index_property(context, data=df_self)
    return index_property


def _get_sample_size(context: GuaranteeCalculationContext, *, length: int) -> int:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    has_n = is_given(kwargs, keyword="n")
    has_frac = is_given(kwargs, keyword="frac")
    if has_n and has_frac:
        raise ValueError("Please enter a value for `frac` OR `n`, not both")
    replace = kwargs.get_const(keyword="replace") is True
    if has_n:
        size = kwargs.get_const(keyword="n")
        if not isinstance(size, int) or isinstance(size, bool):
            # pandas rejects booleans, although they are integers in Python.
            raise ValueError(f"Only integers accepted as `n` values, received {size!r}")
    elif has_frac:
        frac = kwargs.get_const(keyword="frac")
        if not isinstance(frac, int | float):
            raise TypeError(f"`frac` must be a number, received {frac!r}")
        # pandas rounds the fraction of the length to the nearest integer.
        size = round(frac * length)
    else:
        size = _DEFAULT_SAMPLE_SIZE
    if size < 0:
        raise ValueError("A negative number of rows requested")
    if size > length and not replace:
        raise ValueError("Cannot take a larger sample than population when 'replace=False'")
    return size
