"""Guarantees of `DataFrame.rename`, which relabels columns (or the index)."""

from typing import Any

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import get_const_dict, is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, INDEX_PROPERTIES, Unknown
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.calculators.shadow_properties.annotations import COLUMN_STATISTIC_TAG, CORRELATION_TAG
from dille.guarantees.calculators.shadow_properties.registry import load_shadow_properties
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import (
    get_dataframe_axis,
    get_method_endpoints,
    get_self,
    inherit_relabelled_property,
)
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import select_target_columns

_SHADOW_PROPERTIES = load_shadow_properties()
_RELABELLED_PROPERTIES = tuple(
    name for name, prop in _SHADOW_PROPERTIES.items() if COLUMN_STATISTIC_TAG in prop.tags or CORRELATION_TAG in prop.tags
)


@multi_guarantee(
    guarantee_id="DF-0020",
    api_endpoints=get_method_endpoints(method="rename"),
    applies_to=("columns", "column_count", "row_count", "shape", "dtype", *_RELABELLED_PROPERTIES),
)
def dataframe_rename(context: GuaranteeCalculationContext) -> Any:
    """
    Renaming columns only relabels them, so every property is inherited from the column it was renamed from. Renaming
    the index leaves the columns unchanged.
    """
    df_self = get_self(context)
    self_columns = context.state.property_resolver.get_property(node=df_self, property="columns")
    original_columns = list(self_columns)
    mapping = _get_mapping(context, original_columns=original_columns)
    renamed_columns = [mapping.get(column, column) for column in original_columns]
    if context.property_name == "column_count":
        column_count = len(renamed_columns)
        return column_count
    if context.property_name == "columns":
        columns = select_target_columns(context, renamed_columns)
        return columns
    sources = dict(zip(renamed_columns, original_columns))
    prop = inherit_relabelled_property(context, data=df_self, columns=renamed_columns, sources=sources)
    return prop


@multi_guarantee(
    guarantee_id="DF-0095",
    api_endpoints=get_method_endpoints(method="rename"),
    applies_to=INDEX_PROPERTIES,
)
def dataframe_rename_index(context: GuaranteeCalculationContext) -> Any:
    """
    Renaming only the columns keeps the index. Renaming the index entries may make entries equal, so the index is
    unknown; the name of the index is kept either way.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    renames_rows = is_given(kwargs, keyword="mapper") and get_dataframe_axis(kwargs) == 0
    renames_index = is_given(kwargs, keyword="index") or renames_rows
    if renames_index and context.property_name == INDEX_LINEAGE:
        lineage = Unknown()
        return lineage
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property


def _get_mapping(context: GuaranteeCalculationContext, *, original_columns: list[Any]) -> dict[Any, Any]:
    """Resolves the mapping that `DataFrame.rename` applies to the columns, which is empty when it renames the index."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    has_level = is_given(kwargs, keyword="level")
    if has_level:
        raise GuaranteeNotImplementedError("DataFrame.rename guarantees do not support `level`")
    keyword = _get_column_mapping_keyword(kwargs)
    if keyword is None:
        # Only the index is renamed.
        mapping = dict()
        return mapping
    mapping = get_const_dict(kwargs, keyword=keyword)
    absent_columns = [column for column in mapping if column not in original_columns]
    errors = kwargs.get_const(keyword="errors")
    if len(absent_columns) > 0 and errors == "raise":
        raise KeyError(f"{absent_columns!r} not found in axis")
    return mapping


def _get_column_mapping_keyword(kwargs: EnrichedKwargs) -> str | None:
    """Finds the argument that renames the columns: `columns`, or `mapper` along the columns."""
    has_columns = is_given(kwargs, keyword="columns")
    if has_columns:
        # `columns` always renames the columns.
        return "columns"
    has_mapper = is_given(kwargs, keyword="mapper")
    if not has_mapper:
        # Neither argument renames the columns.
        return None
    axis = get_dataframe_axis(kwargs)
    if axis != 1:
        # The mapper is applied to the index by default.
        return None
    # The mapper is applied to the columns.
    return "mapper"
