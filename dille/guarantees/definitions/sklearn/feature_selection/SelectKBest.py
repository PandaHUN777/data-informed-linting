"""Guarantees of `sklearn.feature_selection.SelectKBest`, which keeps the `k` features with the highest scores."""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs, get_fitted_input
from dille.guarantees.decorators import guarantee, multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.sklearn.feature_selection.util import (
    PROPAGATED_PROPERTIES,
    SELECTED_STRUCTURE_PROPERTIES,
    calculate_selected_structure,
    get_input_column_count,
    has_static_constructor_value,
    inherit_selector_input,
    is_integer,
)
from dille.guarantees.util import select_target_columns

_ENDPOINT = "sklearn.feature_selection.SelectKBest"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.fit_transform", f"{_ENDPOINT}.transform")
_SELECT_ALL = "all"


@multi_guarantee(
    guarantee_id="SKB-0001",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=PROPAGATED_PROPERTIES,
)
def select_k_best_propagated_columns(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (feature selection): `columns` is the full set of input columns, and their statistics are inherited
    as if nothing was selected, although only `k` features remain at runtime. `len(columns)` can therefore differ from
    `column_count`.
    """
    return inherit_selector_input(context)


@multi_guarantee(
    guarantee_id="SKB-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=SELECTED_STRUCTURE_PROPERTIES,
    precondition=lambda context: has_static_constructor_value(context, parameter="k"),
)
def select_k_best_structure(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (feature selection): the structure is derived from the input's `column_count` and the explicit `k`
    (default 10; `"all"` keeps every feature), never from the propagated `columns`. A `k` larger than the number of
    features keeps every feature (scikit-learn warns).
    """
    k = get_constructor_kwargs(context).get_const(keyword="k")
    input_column_count = get_input_column_count(context)
    if k == _SELECT_ALL:
        selected_count = input_column_count
    elif is_integer(k):
        selected_count = min(k, input_column_count)
    else:
        raise ValueError(f"SelectKBest requires an integer k or 'all', received {k!r}")
    structure = calculate_selected_structure(context, selected_count=selected_count)
    return structure


@multi_non_derivable_guarantee(
    guarantee_id="SKB-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=SELECTED_STRUCTURE_PROPERTIES,
    precondition=lambda context: not has_static_constructor_value(context, parameter="k"),
    reason="The number of selected features k is computed at runtime",
)
def select_k_best_structure_with_dynamic_k() -> None:
    """Design decision (feature selection): the structure is only derived from statically resolvable arguments."""


@guarantee(
    guarantee_id="SKB-0004",
    api_endpoint=f"{_ENDPOINT}.get_feature_names_out",
    applies_to=("columns",),
)
def select_k_best_feature_names(context: GuaranteeCalculationContext) -> list[Any]:
    """
    The names of the selected features, which a subscript uses as `columns` (e.g., `X[selector.get_feature_names_out()]`).
    Design decision (feature selection): every feature of the fitted data is propagated, as if nothing was selected.
    """
    fit_data = get_fitted_input(context, estimator_endpoint=_ENDPOINT, data_parameter="X")
    fit_columns = context.state.property_resolver.get_property(node=fit_data, property="columns")
    columns = select_target_columns(context, list(fit_columns))
    return columns
