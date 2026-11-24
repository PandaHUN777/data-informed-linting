"""
Guarantees of `sklearn.feature_extraction.text.TfidfTransformer.fit_transform`, which reweights a count matrix by
inverse document frequency and normalizes every row. The columns are those of the count matrix.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, NoIndex
from dille.guarantees.decorators import guarantee, multi_guarantee, non_derivable_guarantee

_ENDPOINT = "sklearn.feature_extraction.text.TfidfTransformer.fit_transform"


@guarantee(
    guarantee_id="TFT-0001",
    api_endpoint=_ENDPOINT,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def tfidf_transformer_structure(context: GuaranteeCalculationContext) -> Any:
    """Every term of the count matrix keeps its column, and every document its row."""
    return inherit_property(context, data_parameter="X")


@guarantee(
    guarantee_id="TFT-0002",
    api_endpoint=_ENDPOINT,
    applies_to=("hasna",),
)
def tfidf_transformer_hasna(context: GuaranteeCalculationContext) -> bool:
    """TfidfTransformer rejects missing values."""
    # Missing values are rejected before transforming.
    return False


@non_derivable_guarantee(
    guarantee_id="TFT-0003",
    api_endpoint=_ENDPOINT,
    applies_to=("nunique", "spearman"),
    reason="Each row is reweighted and normalised by its own term counts",
)
def tfidf_transformer_statistics() -> None:
    """The weight of a term in a document depends on the other terms of that document."""


@multi_guarantee(
    guarantee_id="TFT-0004",
    api_endpoints=(_ENDPOINT,),
    applies_to=(INDEX_LINEAGE,),
)
def tfidf_transformer_index(context: GuaranteeCalculationContext) -> NoIndex:
    """The transformer returns a sparse matrix, which has no index (`set_output` cannot wrap it)."""
    lineage = NoIndex()
    return lineage
