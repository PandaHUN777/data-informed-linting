"""
Guarantees of `DataFrame.sample`, which draws a random sample of rows (or of columns with `axis=1`).

Design decision (sampling): the full set of columns and all of their statistics are propagated as if nothing was
sampled, although this does not hold at runtime. A sample may contain any value of its input (including its missing
values and correlated features), so the classifier remains at risk. The structure is the exception: `row_count`,
`column_count`, and `shape` only follow from the input's `row_count` and `column_count` and from explicit `n` or `frac`
arguments, never from `columns`. Consequently, `len(columns)` can differ from `column_count` (when sampling columns), and
`nunique` can exceed `row_count`.
"""

from typing import Any

from dille.astroid_tools.kwargs.util import is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_dataframe_axis, get_method_endpoints, get_self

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
    precondition=lambda context: _has_static_sample_size(context),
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


@multi_non_derivable_guarantee(
    guarantee_id="DF-0035",
    api_endpoints=_SAMPLE_ENDPOINTS,
    applies_to=_STRUCTURE_PROPERTIES,
    precondition=lambda context: not _has_static_sample_size(context),
    reason="The sample size is computed at runtime (e.g., from the data), so the sampled structure is unknown",
)
def dataframe_sample_structure_with_dynamic_size() -> None:
    """Design decision (sampling): the structure is only derived from explicit, statically resolvable arguments."""


def _has_static_sample_size(context: GuaranteeCalculationContext) -> bool:
    """Tests whether `n` and `frac` are constants (or not given), which fixes the sample size without running the code."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    for keyword in ("n", "frac"):
        if not is_given(kwargs, keyword=keyword):
            continue
        try:
            value = kwargs.get_const(keyword=keyword)
        except NotImplementedError:
            # The argument is computed, e.g., from the length of the data.
            return False
        if not isinstance(value, int | float) or isinstance(value, bool):
            # Other constants are not sample sizes.
            return False
    # Both arguments are constants or absent.
    return True


def _get_sample_size(context: GuaranteeCalculationContext, *, length: int) -> int:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    has_n = is_given(kwargs, keyword="n")
    has_frac = is_given(kwargs, keyword="frac")
    if has_n and has_frac:
        raise ValueError("Please enter a value for `frac` OR `n`, not both")
    replace = kwargs.get_const(keyword="replace") is True
    if has_n:
        size = kwargs.get_const(keyword="n")
    elif has_frac:
        # pandas rounds the fraction of the length to the nearest integer.
        size = round(kwargs.get_const(keyword="frac") * length)
    else:
        size = _DEFAULT_SAMPLE_SIZE
    if size < 0:
        raise ValueError("A negative number of rows requested")
    if size > length and not replace:
        raise ValueError("Cannot take a larger sample than population when 'replace=False'")
    return size
