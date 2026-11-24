"""
Guarantees of `DataFrame.where`, which replaces the values for which a condition does not hold. Which cells are
replaced depends on an arbitrary per-cell condition, so only the structure is derivable.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self

_WHERE_ENDPOINTS = get_method_endpoints(method="where")


@multi_guarantee(
    guarantee_id="DF-0052",
    api_endpoints=_WHERE_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def dataframe_where_structure(context: GuaranteeCalculationContext) -> Any:
    """Values are replaced in place, so every row and column is kept."""
    return inherit_property(context, data_parameter="self")


@multi_non_derivable_guarantee(
    guarantee_id="DF-0053",
    api_endpoints=_WHERE_ENDPOINTS,
    applies_to=("nunique", "hasna", "spearman"),
    reason="Which cells are replaced depends on an arbitrary per-cell condition",
)
def dataframe_where_statistics() -> None:
    """The condition is evaluated on the data, cell by cell."""


@multi_guarantee(
    guarantee_id="DF-0028",
    api_endpoints=_WHERE_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_where_index(context: GuaranteeCalculationContext) -> Any:
    """Replacing the values where `cond` is false keeps every row with its index entry."""
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property
