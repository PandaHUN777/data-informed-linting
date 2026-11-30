from pandas import Series, to_numeric

from dille.guarantees.calculators.shadow_properties.annotations import COLUMN_STATISTIC_TAG, shadow_property


@shadow_property(tags=(COLUMN_STATISTIC_TAG,))
def is_parseable_to_numeric(series: Series):
    return ~to_numeric(series, errors="coerce").isna().all()


@shadow_property(input_type="either")
def is_nd_array():
    """Whether the data is a NumPy array. Root datasets are always loaded as DataFrames."""
    return False
