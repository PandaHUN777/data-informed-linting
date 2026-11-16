import pytest

from dille.guarantees.calculators.shadow_properties.annotations import COLUMN_STATISTIC_TAG, CORRELATION_TAG
from dille.guarantees.calculators.shadow_properties.registry import load_shadow_properties


def test_loads_the_shadow_properties_once():
    shadow_properties = load_shadow_properties()
    assert load_shadow_properties() is shadow_properties
    assert {"columns", "dtype", "mean", "pearson", "vif"}.issubset(shadow_properties)


def test_cannot_change_the_cached_shadow_properties():
    shadow_properties = load_shadow_properties()
    with pytest.raises(TypeError):
        shadow_properties["mean"] = shadow_properties["max"]  # type: ignore[index]


def test_records_the_input_type_of_every_shadow_property():
    shadow_properties = load_shadow_properties()
    assert shadow_properties["mean"].input_type == "series"
    assert shadow_properties["columns"].input_type == "either"


def test_tags_column_statistics_and_correlations():
    shadow_properties = load_shadow_properties()
    statistics = {name for name, prop in shadow_properties.items() if COLUMN_STATISTIC_TAG in prop.tags}
    correlations = {name for name, prop in shadow_properties.items() if CORRELATION_TAG in prop.tags}
    assert correlations == {"pearson", "spearman", "kendall"}
    assert {"hasna", "mean", "nunique", "value_counts"}.issubset(statistics)
    # Type information and properties of the whole dataset do not summarize the values of a single column.
    assert statistics.isdisjoint({"columns", "column_count", "dtype", "is_nd_array", "row_count", "shape", "vif"})
    assert statistics.isdisjoint(correlations)
