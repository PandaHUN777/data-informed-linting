"""The `is_nd_array` property of the DataFrames that the constructor and the DataFrame methods return."""

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import DATAFRAME_ENDPOINTS, get_method_endpoints

# `copy` is left out, as it inherits every property from `self`.
_DATAFRAME_RESULT_ENDPOINTS = (
    *DATAFRAME_ENDPOINTS,
    *get_method_endpoints(method="drop"),
    *get_method_endpoints(method="drop_duplicates"),
    *get_method_endpoints(method="dropna"),
    *get_method_endpoints(method="fillna"),
    *get_method_endpoints(method="rename"),
)


@multi_guarantee(
    guarantee_id="DF-0025",
    api_endpoints=_DATAFRAME_RESULT_ENDPOINTS,
    applies_to=("is_nd_array",),
)
def dataframe_is_not_nd_array(context: GuaranteeCalculationContext) -> bool:
    # The constructor and these methods always return a DataFrame.
    return False
