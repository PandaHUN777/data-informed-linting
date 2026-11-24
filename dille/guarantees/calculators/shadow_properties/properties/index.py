from collections.abc import Hashable

from pandas import DataFrame, MultiIndex, RangeIndex

from dille.guarantees.calculators.index_lineage import IndexLineage, Range, Unknown
from dille.guarantees.calculators.shadow_properties.annotations import shadow_property
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

# These calculators describe the index of the loaded dataset, which respects every argument of the reading call (e.g.,
# `index_col`), so it is the index of the result.


@shadow_property(input_type="either")
def index_lineage(dataset: DataFrame) -> IndexLineage:
    """The index of the loaded dataset: a default index, or an index that is not tracked."""
    has_default_index = dataset.index.equals(RangeIndex(len(dataset)))
    if has_default_index:
        lineage = Range(length=len(dataset))
        return lineage
    lineage = Unknown()
    return lineage


@shadow_property(input_type="either")
def index_name(dataset: DataFrame) -> Hashable | None:
    """The name of the index of the loaded dataset."""
    if isinstance(dataset.index, MultiIndex):
        # Like `set_index` with several keys, a MultiIndex has several names.
        raise GuaranteeNotImplementedError("A MultiIndex, which has several names, is not supported")
    name = dataset.index.name
    return name
