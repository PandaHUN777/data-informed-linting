"""Guarantees of `sklearn.feature_selection.RFE`, which recursively eliminates the least important features."""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.sklearn.feature_selection.util import (
    PROPAGATED_PROPERTIES,
    SELECTED_STRUCTURE_PROPERTIES,
    calculate_selected_structure,
    get_input_column_count,
    inherit_selector_input,
    is_integer,
)
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property

_ENDPOINT = "sklearn.feature_selection.RFE"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.fit_transform", f"{_ENDPOINT}.transform")


@multi_guarantee(
    guarantee_id="RFE-0001",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=PROPAGATED_PROPERTIES,
)
def rfe_propagated_columns(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (feature selection): `columns` is the full set of input columns, and their statistics are inherited
    as if nothing was eliminated, although only `n_features_to_select` features remain at runtime. `len(columns)` can
    therefore differ from `column_count`.
    """
    return inherit_selector_input(context)


@multi_guarantee(
    guarantee_id="RFE-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=SELECTED_STRUCTURE_PROPERTIES,
)
def rfe_structure(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (feature selection): the structure is derived from the input's `column_count` and the explicit
    `n_features_to_select`, never from the propagated `columns`: `None` keeps half of the features (rounded down), an
    integer keeps that many (or every feature if it is larger), and a fraction keeps that share (truncated).
    """
    constructor_kwargs = get_constructor_kwargs(context)
    n_features_to_select = constructor_kwargs.get_const(keyword="n_features_to_select")
    input_column_count = get_input_column_count(context)
    if n_features_to_select is None:
        selected_count = input_column_count // 2
    elif is_integer(n_features_to_select):
        selected_count = min(n_features_to_select, input_column_count)
    elif isinstance(n_features_to_select, float):
        selected_count = int(input_column_count * n_features_to_select)
    else:
        raise ValueError(f"RFE requires a number of features to select, received {n_features_to_select!r}")
    structure = calculate_selected_structure(context, selected_count=selected_count)
    return structure


@multi_guarantee(
    guarantee_id="RFE-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def rfe_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property
