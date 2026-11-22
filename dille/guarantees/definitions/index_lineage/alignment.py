"""
Guarantees of the `index_lineage` and `index_name` of operations that combine frames: `pandas.concat`, merges, joins,
and `DataFrame.align`. Operations that align rows by index keep the index that `align_indexes` derives. The name of a
joined index is only derivable if all frames share it (see `_get_joined_name`).
"""

from collections.abc import Hashable, Sequence
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.util import is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_NAME,
    INDEX_PROPERTIES,
    Unknown,
    fresh_index_property,
    inherit_index_property,
    resolve_index_name,
)
from dille.guarantees.decorators import guarantee, multi_guarantee
from dille.guarantees.definitions.pandas.concat import get_columnwise_alignment, get_concatenated_objects, is_columnwise
from dille.guarantees.definitions.pandas.core.frame.DataFrame.align import (
    ALIGN_ENDPOINTS,
    get_align_axis,
    get_align_join,
    get_row_alignment,
)
from dille.guarantees.definitions.pandas.core.frame.DataFrame.join import JOIN_ENDPOINTS, get_join_alignment, get_join_frames
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_self
from dille.guarantees.definitions.pandas.merge import (
    MERGE_ENDPOINTS,
    MergeKind,
    get_index_merge_alignment,
    get_merge_kind,
    get_merge_sides,
)
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError


@guarantee(
    guarantee_id="IL-0018",
    api_endpoint="pandas.concat",
    applies_to=INDEX_PROPERTIES,
)
def concat_index(context: GuaranteeCalculationContext) -> Any:
    """
    Row-wise concatenation stacks the indexes of the inputs, whose entries may repeat, unless `ignore_index` replaces
    them by a default index; a single input keeps its index. Column-wise concatenation aligns the rows of the inputs on
    their indexes (`ignore_index` only relabels the columns). The index keeps a name that all inputs share; names that
    differ are dropped (row-wise), or depend on the order of the index entries (column-wise).
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    objects = get_concatenated_objects(context)
    if is_given(kwargs, keyword="keys") and not is_columnwise(context):
        raise GuaranteeNotImplementedError("Row-wise concatenation with keys creates a MultiIndex")
    if not is_columnwise(context) and kwargs.get_const(keyword="ignore_index") is True:
        index_property = fresh_index_property(context)
        return index_property
    if len(objects) == 1:
        index_property = inherit_index_property(context, data=objects[0])
        return index_property
    if context.property_name == INDEX_NAME:
        name = _get_concatenated_name(context, frames=objects)
        return name
    if not is_columnwise(context):
        # Stacked index entries may repeat.
        lineage = Unknown()
        return lineage
    alignment = get_columnwise_alignment(context, objects=objects)
    lineage = alignment.lineage
    return lineage


@multi_guarantee(
    guarantee_id="IL-0019",
    api_endpoints=MERGE_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def merge_index(context: GuaranteeCalculationContext) -> Any:
    """
    Merging on key columns (or a cross join) gives a new default index. Merging on the indexes of both sides aligns the
    rows like a join. Merging a key column on one side with the index on the other gives an index that is not resolved.
    """
    kind = get_merge_kind(context)
    if kind in (MergeKind.KEY_COLUMNS, MergeKind.CROSS):
        index_property = fresh_index_property(context)
        return index_property
    if kind == MergeKind.MIXED and context.property_name == INDEX_NAME:
        raise GuaranteeNotImplementedError("The index of a merge on a key column and an index is not resolved")
    if kind == MergeKind.MIXED:
        lineage = Unknown()
        return lineage
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    how = kwargs.get_const(keyword="how")
    if context.property_name == INDEX_NAME:
        name = _get_joined_name(context, frames=get_merge_sides(context), how=how)
        return name
    alignment = get_index_merge_alignment(context)
    lineage = alignment.lineage
    return lineage


@multi_guarantee(
    guarantee_id="IL-0020",
    api_endpoints=JOIN_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def join_index(context: GuaranteeCalculationContext) -> Any:
    """
    A join on the indexes aligns the rows of both frames. A join on a key column (`on`) keeps the index of the frame it
    is called on if the index of the other frame is tracked (unique).
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    frames = get_join_frames(context)
    if context.property_name == INDEX_NAME and is_given(kwargs, keyword="on"):
        name = resolve_index_name(context, node=frames[0])
        return name
    if context.property_name == INDEX_NAME:
        name = _get_joined_name(context, frames=frames, how=kwargs.get_const(keyword="how"))
        return name
    alignment = get_join_alignment(context)
    lineage = alignment.lineage
    return lineage


@multi_guarantee(
    guarantee_id="IL-0021",
    api_endpoints=ALIGN_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def align_index(context: GuaranteeCalculationContext) -> Any:
    """
    Aligning only the columns keeps the rows of each frame. Aligning the rows gives both results the index of the row
    alignment (see `align_indexes`).
    """
    if context.output_idx not in (0, 1):
        raise ValueError("The results of DataFrame.align must be unpacked into the left and the right frame")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    frames = (get_self(context), kwargs.get(keyword="other", obj_type=nodes.NodeNG))
    if get_align_axis(kwargs) == 1:
        index_property = inherit_index_property(context, data=frames[context.output_idx])
        return index_property
    if context.property_name == INDEX_NAME:
        name = _get_joined_name(context, frames=frames, how=get_align_join(kwargs))
        return name
    alignment = get_row_alignment(context)
    lineage = alignment.lineage
    return lineage


def _get_joined_name(context: GuaranteeCalculationContext, *, frames: Sequence[nodes.NodeNG], how: str) -> Hashable | None:
    """
    pandas names a joined index after the left index, the right index, or neither, depending on whether the indexes
    are equal and sorted (e.g., a right join of unsorted indexes keeps the right name, unless the indexes are equal). The
    order of the index entries is not known, so the name is only derivable if every frame has the same name.
    """
    names = [resolve_index_name(context, node=frame) for frame in frames]
    if any(name != names[0] for name in names):
        raise GuaranteeNotDerivableError(
            context, reason=f"The name of a {how} join of differently named indexes depends on the order of their entries"
        )
    name = names[0]
    return name


def _get_concatenated_name(context: GuaranteeCalculationContext, *, frames: Sequence[nodes.NodeNG]) -> Hashable | None:
    """
    Row-wise concatenation keeps a name that all inputs share, and drops names that differ. Column-wise concatenation
    joins the indexes, which keeps a shared name as well (see `_get_joined_name`).
    """
    if is_columnwise(context):
        name = _get_joined_name(context, frames=frames, how="column-wise")
        return name
    names = [resolve_index_name(context, node=frame) for frame in frames]
    if any(name != names[0] for name in names):
        # pandas drops names that differ.
        return None
    shared_name = names[0]
    return shared_name
