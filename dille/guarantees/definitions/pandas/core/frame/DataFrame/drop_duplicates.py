"""Guarantees of `DataFrame.drop_duplicates`, which removes the rows whose considered values occurred before."""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import fresh_index_property, subset_index_property
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import (
    get_method_endpoints,
    get_self,
    get_subset_columns,
    ignores_index,
)
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

_DROP_DUPLICATES_ENDPOINTS = get_method_endpoints(method="drop_duplicates")


@multi_guarantee(
    guarantee_id="DF-0021",
    api_endpoints=_DROP_DUPLICATES_ENDPOINTS,
    applies_to=("columns", "column_count", "dtype"),
)
def dataframe_drop_duplicates_structure(context: GuaranteeCalculationContext) -> Any:
    """Removing rows never changes the columns or their dtypes."""
    return inherit_property(context, data_parameter="self")


@multi_non_derivable_guarantee(
    guarantee_id="DF-0022",
    api_endpoints=_DROP_DUPLICATES_ENDPOINTS,
    applies_to=("row_count", "shape"),
    precondition=lambda context: _considers_several_columns(context),
    reason="The number of duplicate rows depends on the joint distribution of the compared columns",
)
def dataframe_drop_duplicates_rows() -> None:
    """Rows are compared on several columns, whose combinations the per-column properties do not describe."""


@multi_guarantee(
    guarantee_id="DF-0023",
    api_endpoints=_DROP_DUPLICATES_ENDPOINTS,
    applies_to=("row_count", "shape"),
    precondition=lambda context: not _considers_several_columns(context),
)
def dataframe_drop_duplicates_rows_of_one_column(context: GuaranteeCalculationContext) -> Any:
    # TODO: Calculate the rows that are kept when comparing a single column. With `keep="first"` or `keep="last"`,
    # `row_count` is `nunique + (1 if hasna else 0)`. With `keep=False`, it is the number of values with a count of 1,
    # plus 1 if exactly one value is missing. In object columns with two or more missing values, raise
    # `GuaranteeNotDerivableError` instead: `drop_duplicates` treats `None` and `NaN` as different values, whereas
    # `nunique`, `value_counts`, and `hasna` treat both as missing.
    raise GuaranteeNotImplementedError("drop_duplicates on a single column is not implemented yet")


@multi_guarantee(
    guarantee_id="DF-0024",
    api_endpoints=_DROP_DUPLICATES_ENDPOINTS,
    applies_to=("nunique", "unique", "min", "max", "hasna"),
)
def dataframe_drop_duplicates_value_sets(context: GuaranteeCalculationContext) -> Any:
    # TODO: With `keep="first"` or `keep="last"`, every distinct row of the compared columns is kept, so the set of
    # values of these columns is unchanged (and that of all columns when `subset` is not given). These properties can
    # then be inherited from `self`.
    raise GuaranteeNotImplementedError("drop_duplicates value sets are not implemented yet")


def _considers_several_columns(context: GuaranteeCalculationContext) -> bool:
    """Tests whether `DataFrame.drop_duplicates` compares rows on several columns: `subset`, or all columns."""
    df_self = get_self(context)
    considered_columns = get_subset_columns(context, df_self=df_self)
    considers_several_columns = len(considered_columns) > 1
    return considers_several_columns


@multi_non_derivable_guarantee(
    guarantee_id="DF-0060",
    api_endpoints=_DROP_DUPLICATES_ENDPOINTS,
    applies_to=("value_counts", "spearman"),
    reason="Which rows are duplicates depends on the joint distribution of the compared columns",
)
def dataframe_drop_duplicates_counts() -> None:
    """Design decision (sampling) does not apply: removing duplicates is a deterministic filter on the data."""


@multi_guarantee(
    guarantee_id="DF-0085",
    api_endpoints=_DROP_DUPLICATES_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_drop_duplicates_index(context: GuaranteeCalculationContext) -> Any:
    """
    Removing duplicate rows keeps a subset of the rows with their index entries, unless `ignore_index` replaces the
    index by a default index.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if ignores_index(kwargs):
        index_property = fresh_index_property(context)
        return index_property
    index_property = subset_index_property(context, data=get_self(context))
    return index_property
