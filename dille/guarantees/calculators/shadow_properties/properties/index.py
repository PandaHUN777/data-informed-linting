from collections.abc import Hashable

import astroid.nodes as nodes
from pandas import DataFrame, RangeIndex

from dille.astroid_tools.kwargs.util import is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import IndexLineage, Range, Unknown
from dille.guarantees.calculators.shadow_properties.annotations import shadow_property
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

# These calculators describe the index of the loaded dataset as it is: a sampled backend, for example, loads a subset of
# the index.
# TODO: The data loaders read the file without the arguments of the call (e.g., `index_col`, `usecols`, or `nrows`), which
# affects every property. These calculators only guard against an `index_col` that the loaded dataset lacks, as its
# default index would otherwise be aligned row for row with other default indexes.


@shadow_property(input_type="either")
def index_lineage(dataset: DataFrame, context: GuaranteeCalculationContext) -> IndexLineage:
    """The index of the loaded dataset: a default index, or an index that is not tracked."""
    if _sets_index_column(context):
        # The loaded dataset has a default index instead of the column that `index_col` makes the index.
        lineage = Unknown()
        return lineage
    has_default_index = dataset.index.equals(RangeIndex(len(dataset)))
    if has_default_index:
        lineage = Range(length=len(dataset))
        return lineage
    lineage = Unknown()
    return lineage


@shadow_property(input_type="either")
def index_name(dataset: DataFrame, context: GuaranteeCalculationContext) -> Hashable | None:
    """The name of the index of the loaded dataset."""
    if _sets_index_column(context):
        raise GuaranteeNotImplementedError("The data loaders ignore `index_col`, which names the index after its column")
    name = dataset.index.name
    return name


def _sets_index_column(context: GuaranteeCalculationContext) -> bool:
    """Tests whether the reading call makes columns of the file the index (`index_col`), unless it is `False`."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if not kwargs.has(keyword="index_col"):
        # Readers without the argument keep a default index.
        return False
    if not is_given(kwargs, keyword="index_col"):
        # `index_col=None` keeps a default index.
        return False
    index_col = kwargs.get_value(keyword="index_col")
    keeps_default_index = isinstance(index_col, nodes.Const) and index_col.value is False
    sets_index_column = not keeps_default_index
    return sets_index_column
