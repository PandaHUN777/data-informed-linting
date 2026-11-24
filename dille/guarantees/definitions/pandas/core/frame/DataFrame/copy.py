"""Guarantees of `DataFrame.copy`."""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self


@multi_guarantee(
    guarantee_id="DF-0007",
    api_endpoints=get_method_endpoints(method="copy"),
    applies_to=("*",),
    applies_not_to=INDEX_PROPERTIES,
)
def dataframe_copy_properties(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="DF-0083",
    api_endpoints=get_method_endpoints(method="copy"),
    applies_to=INDEX_PROPERTIES,
)
def dataframe_copy_index(context: GuaranteeCalculationContext) -> Any:
    """A copy keeps every row with its index entry."""
    index_property = inherit_index_property(context, data=get_self(context))
    return index_property
