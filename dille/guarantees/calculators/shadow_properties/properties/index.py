from pandas import DataFrame, RangeIndex

from dille.guarantees.calculators.index_lineage import IndexLineage, Range, Unknown
from dille.guarantees.calculators.shadow_properties.annotations import shadow_property

# The file readers derive the index properties with their own guarantees (see PRC-0003 in
# `dille.guarantees.definitions.pandas.read_csv`), so precomputed files need not contain them. These calculators
# describe the loaded dataset as it is, which a sampled backend loads with a subset of the index.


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
def index_name(dataset: DataFrame):
    """The name of the index of the loaded dataset."""
    name = dataset.index.name
    return name
