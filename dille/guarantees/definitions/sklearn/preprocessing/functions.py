"""
Guarantees of the functional forms of the scikit-learn scalers: `scale` (StandardScaler), `minmax_scale`
(MinMaxScaler), and `normalize` (Normalizer). Along `axis=0`, they scale every feature by a positive affine map; along
the other axis, they scale every row by its own statistics.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, NoIndex
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee

_MODULE = "sklearn.preprocessing"
_SCALE_ENDPOINTS = (f"{_MODULE}.scale", f"{_MODULE}.minmax_scale")
_NORMALIZE_ENDPOINTS = (f"{_MODULE}.normalize",)
_ROW_SCALING_REASON = "Each row is scaled by its own statistics, which depend on all features of that row"


@multi_guarantee(
    guarantee_id="SCL-0001",
    api_endpoints=_SCALE_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape", "hasna"),
)
def scale_structure(context: GuaranteeCalculationContext) -> Any:
    """Scaling keeps the rows and columns, and missing values are kept along either axis."""
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="SCL-0002",
    api_endpoints=_SCALE_ENDPOINTS,
    applies_to=("nunique", "spearman"),
    precondition=lambda context: _scales_features(context),
)
def scale_feature_order_invariants(context: GuaranteeCalculationContext) -> Any:
    """Along `axis=0`, every feature is mapped by a positive affine function, which keeps its distinct values and ranks."""
    return inherit_property(context, data_parameter="X")


@multi_non_derivable_guarantee(
    guarantee_id="SCL-0003",
    api_endpoints=_SCALE_ENDPOINTS,
    applies_to=("nunique", "spearman"),
    precondition=lambda context: not _scales_features(context),
    reason=_ROW_SCALING_REASON,
)
def scale_row_statistics() -> None:
    """Along `axis=1`, every row is standardized or rescaled on its own."""


@multi_guarantee(
    guarantee_id="SCL-0004",
    api_endpoints=_NORMALIZE_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def normalize_structure(context: GuaranteeCalculationContext) -> Any:
    """Normalizing keeps the rows and columns."""
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="SCL-0005",
    api_endpoints=_NORMALIZE_ENDPOINTS,
    applies_to=("hasna",),
)
def normalize_hasna(context: GuaranteeCalculationContext) -> bool:
    """`normalize` rejects inputs with missing values along either axis."""
    # Missing values are rejected before normalizing.
    return False


@multi_guarantee(
    guarantee_id="SCL-0006",
    api_endpoints=_NORMALIZE_ENDPOINTS,
    applies_to=("nunique", "spearman"),
    precondition=lambda context: _scales_features(context),
)
def normalize_feature_order_invariants(context: GuaranteeCalculationContext) -> Any:
    """
    Along `axis=0`, every feature is divided by its own (positive) norm; an all-zero feature is left unchanged. This
    keeps the distinct values and ranks of every feature.
    """
    return inherit_property(context, data_parameter="X")


@multi_non_derivable_guarantee(
    guarantee_id="SCL-0007",
    api_endpoints=_NORMALIZE_ENDPOINTS,
    applies_to=("nunique", "spearman"),
    precondition=lambda context: not _scales_features(context),
    reason="Each row is divided by its own norm, which depends on all features of that row",
)
def normalize_row_statistics() -> None:
    """`normalize` divides the rows by their norms by default (`axis=1`)."""


@multi_guarantee(
    guarantee_id="SCL-0008",
    api_endpoints=(*_SCALE_ENDPOINTS, *_NORMALIZE_ENDPOINTS),
    applies_to=(INDEX_LINEAGE,),
)
def preprocessing_function_index(context: GuaranteeCalculationContext) -> NoIndex:
    """These functions return arrays, which have no index."""
    lineage = NoIndex()
    return lineage


def _scales_features(context: GuaranteeCalculationContext) -> bool:
    """Tests whether the function scales every feature (`axis=0`) rather than every row (`axis=1`)."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    axis = kwargs.get_const(keyword="axis")
    scales_features = axis == 0
    return scales_features
