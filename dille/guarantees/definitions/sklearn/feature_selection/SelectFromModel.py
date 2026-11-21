"""
Guarantees of `sklearn.feature_selection.SelectFromModel`, which keeps the features whose importance in a fitted model
exceeds a threshold, up to `max_features` of them.
"""

import math
from typing import Any

from dille.astroid_tools.kwargs.util import is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs
from dille.guarantees.decorators import guarantee, non_derivable_guarantee
from dille.guarantees.definitions.sklearn.feature_selection.util import (
    PROPAGATED_PROPERTIES,
    SELECTED_STRUCTURE_PROPERTIES,
    calculate_selected_structure,
    get_input_column_count,
    inherit_selector_input,
    is_integer,
)
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.static_values import resolve_static_value

_ENDPOINT = "sklearn.feature_selection.SelectFromModel.transform"


@guarantee(
    guarantee_id="SFM-0001",
    api_endpoint=_ENDPOINT,
    applies_to=PROPAGATED_PROPERTIES,
)
def select_from_model_propagated_columns(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (feature selection): `columns` is the full set of input columns, and their statistics are inherited
    as if nothing was selected, although only the important features remain at runtime. `len(columns)` can therefore
    differ from `column_count`.
    """
    return inherit_selector_input(context)


@guarantee(
    guarantee_id="SFM-0002",
    api_endpoint=_ENDPOINT,
    applies_to=SELECTED_STRUCTURE_PROPERTIES,
    precondition=lambda context: _selects_max_features(context),
)
def select_from_model_structure(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (feature selection): the structure is derived from the explicit `max_features` only. With
    `threshold=-numpy.inf`, every feature passes the threshold, so exactly `max_features` features are selected.
    """
    max_features = get_constructor_kwargs(context).get_const(keyword="max_features")
    input_column_count = get_input_column_count(context)
    if max_features > input_column_count:
        raise ValueError(f"max_features == {max_features}, must be <= {input_column_count}")
    structure = calculate_selected_structure(context, selected_count=max_features)
    return structure


@non_derivable_guarantee(
    guarantee_id="SFM-0003",
    api_endpoint=_ENDPOINT,
    applies_to=SELECTED_STRUCTURE_PROPERTIES,
    precondition=lambda context: not _selects_max_features(context),
    reason="How many features pass the threshold depends on the fitted model's coefficients or importances",
)
def select_from_model_structure_by_threshold() -> None:
    """Without `max_features` and `threshold=-numpy.inf`, the threshold decides how many features remain."""


def _selects_max_features(context: GuaranteeCalculationContext) -> bool:
    """Tests whether exactly `max_features` features are selected: an integer `max_features` and a `-inf` threshold."""
    constructor_kwargs = get_constructor_kwargs(context)
    if not is_given(constructor_kwargs, keyword="max_features") or not is_given(constructor_kwargs, keyword="threshold"):
        # Without either argument, the threshold decides.
        return False
    try:
        max_features = constructor_kwargs.get_const(keyword="max_features")
    except NotImplementedError:
        # A callable or computed `max_features`.
        return False
    if not is_integer(max_features):
        # A float `max_features` is rejected by scikit-learn.
        return False
    try:
        threshold = resolve_static_value(context, node=constructor_kwargs.get_node(keyword="threshold"))
    except GuaranteeNotImplementedError:
        # A computed threshold.
        return False
    selects_max_features = isinstance(threshold, float) and math.isinf(threshold) and threshold < 0
    return selects_max_features
