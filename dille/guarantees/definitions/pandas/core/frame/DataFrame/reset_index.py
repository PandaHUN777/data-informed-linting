"""
Guarantees of `DataFrame.reset_index`, which replaces the index by a default one.

- With `drop=True`, the old index is discarded, so every column, row, and value is unchanged.
- With `drop=False` (the default), the old index is inserted as the first column. It is named after `names` if given,
  after the index if that is named (the `index_name` property), and `index` otherwise (or `level_0` if a column is
  already named `index`). Its values are the old index entries, whose statistics follow from the `index_lineage` property (see
  `calculate_index_statistic`). The other columns are unchanged, but their correlations include the inserted column,
  whose correlations depend on the order of the rows, so `spearman` is not derivable.
"""

from collections.abc import Hashable
from typing import Any

from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import resolve_index_lineage, resolve_index_name, resolve_row_count
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.index_lineage.index_values import calculate_index_statistic
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import select_target_columns

_RESET_INDEX_ENDPOINTS = get_method_endpoints(method="reset_index")
_DEFAULT_NAME = "index"
_FALLBACK_NAME = "level_0"
_UNSUPPORTED_OPTIONS = ("level", "col_level", "col_fill", "allow_duplicates")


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
    ),
)
def dataframe_reset_index(context: GuaranteeCalculationContext) -> Any:
    """
    With `drop=True`, every column, row, and value is unchanged. Otherwise, the old index is inserted as the first
    column, whose statistics follow from the old index; the other columns are unchanged.
    """
    _check_options(context)
    if _drops_index(context):
        prop = inherit_property(context, data_parameter="self")
        return prop
    df_self = get_self(context)
    self_columns = list(context.state.property_resolver.get_property(node=df_self, property="columns"))
    inserted_column = _get_inserted_column(context, columns=self_columns)
    columns = [inserted_column, *self_columns]
    match context.property_name:
        case "columns":
            prop = select_target_columns(context, columns)
        case "column_count":
            prop = len(columns)
        case "row_count":
            prop = context.state.property_resolver.get_property(node=df_self, property="row_count")
        case "shape":
            row_count = context.state.property_resolver.get_property(node=df_self, property="row_count")
            prop = (row_count, len(columns)) if context.target_column is None else (row_count,)
        case _ if context.target_column == inserted_column:
            lineage = resolve_index_lineage(context, node=df_self)
            row_count = resolve_row_count(context, node=df_self)
            prop = calculate_index_statistic(context, lineage=lineage, row_count=row_count)
        case _ if context.target_column in self_columns:
            prop = context.state.property_resolver.get_property(
                node=df_self, property=context.property_name, column_name=context.target_column
            )
        case _:
            raise KeyError(f"Column {context.target_column!r} is not part of the result")
    return prop


@multi_guarantee(
    guarantee_id="DF-0077",
    api_endpoints=_RESET_INDEX_ENDPOINTS,
    applies_to=("spearman",),
    precondition=lambda context: _drops_index(context),
)
def dataframe_reset_index_dropped_spearman(context: GuaranteeCalculationContext) -> Any:
    """With `drop=True`, every column is unchanged, so are their correlations."""
    return inherit_property(context, data_parameter="self")


@multi_non_derivable_guarantee(
    guarantee_id="DF-0078",
    api_endpoints=_RESET_INDEX_ENDPOINTS,
    applies_to=("spearman",),
    precondition=lambda context: not _drops_index(context),
    reason="The correlations with the inserted index column depend on the order of the rows",
)
def dataframe_reset_index_inserted_spearman() -> None:
    """The correlations of every column include the inserted column of the old index."""


def _drops_index(context: GuaranteeCalculationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    drops_index = kwargs.get_const(keyword="drop") is True
    return drops_index


def _check_options(context: GuaranteeCalculationContext) -> None:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    for option in _UNSUPPORTED_OPTIONS:
        if kwargs.has(keyword=option) and not kwargs.is_default_kwarg(keyword=option):
            raise GuaranteeNotImplementedError(f"reset_index guarantees do not support `{option}`")


def _get_inserted_column(context: GuaranteeCalculationContext, *, columns: list[Any]) -> Hashable:
    """Names the column of the old index like pandas does, which raises if a column of that name already exists."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if is_given(kwargs, keyword="names"):
        names = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword="names"))
        name = _get_single_name(names)
    else:
        name = resolve_index_name(context, node=get_self(context))
    if name is None:
        name = _DEFAULT_NAME if _DEFAULT_NAME not in columns else _FALLBACK_NAME
    if name in columns:
        raise ValueError(f"cannot insert {name}, already exists")
    return name


def _get_single_name(names: Any) -> Hashable:
    if not isinstance(names, list | tuple):
        return names
    if len(names) != 1:
        raise GuaranteeNotImplementedError("Several names are only valid for a MultiIndex, which is not supported")
    name = names[0]
    return name
