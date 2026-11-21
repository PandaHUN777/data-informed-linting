"""Guarantees of the `index_lineage` of NumPy functions, which return arrays: their rows have positions but no labels."""

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, NoLabels
from dille.guarantees.decorators import multi_guarantee

_ARRAY_ENDPOINTS = (
    "numpy.array",
    "numpy.column_stack",
    "numpy.concatenate",
    "numpy.hstack",
    "numpy.vstack",
    "numpy.where",
)


@multi_guarantee(
    guarantee_id="IL-0029",
    api_endpoints=_ARRAY_ENDPOINTS,
    applies_to=(INDEX_LINEAGE,),
)
def numpy_array_index(context: GuaranteeCalculationContext) -> NoLabels:
    """
    An array identifies its rows by position only, whatever the labels of its input. Building a frame from it gives a
    new default index (see the DataFrame constructor), unless `index` provides labels.
    """
    lineage = NoLabels()
    return lineage
