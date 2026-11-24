"""
Guarantees of `sklearn.decomposition.IncrementalPCA.fit_transform` (incremental principal component analysis). Its components are labelled `incrementalpca0`,
`incrementalpca1`, ..., as by `get_feature_names_out()`. Only properties that hold for every component are derivable.
"""

from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.sklearn_util import calculate_component_structure, get_constructor_kwargs
from dille.guarantees.decorators import guarantee, multi_guarantee, non_derivable_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

_ESTIMATOR = "sklearn.decomposition.IncrementalPCA"
_ENDPOINT = f"{_ESTIMATOR}.fit_transform"
_COMPONENT_PREFIX = "incrementalpca"


@guarantee(
    guarantee_id="IPCA-0001",
    api_endpoint=_ENDPOINT,
    applies_to=("columns", "column_count", "row_count", "shape", "hasna"),
)
def incrementalpca_structure(context: GuaranteeCalculationContext) -> Any:
    """There are `n_components` components and one row per sample; IncrementalPCA rejects missing values (scikit-learn 1.7)."""
    structure = calculate_component_structure(context, prefix=_COMPONENT_PREFIX, get_component_count=_get_component_count)
    return structure


@non_derivable_guarantee(
    guarantee_id="IPCA-0002",
    api_endpoint=_ENDPOINT,
    applies_to=("nunique", "spearman"),
    reason="Components are projections or embeddings of all features together",
)
def incrementalpca_component_statistics() -> None:
    """The values of a component depend on the joint distribution of all features (cf. PCA-0007)."""


@multi_guarantee(
    guarantee_id="IPCA-0003",
    api_endpoints=(_ENDPOINT,),
    applies_to=INDEX_PROPERTIES,
)
def incremental_pca_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property


def _get_component_count(context: GuaranteeCalculationContext, row_count: int, column_count: int) -> int:
    """
    Without `n_components`, IncrementalPCA keeps as many components as the first batch allows: the minimum of the
    number of samples, the batch size (5 times the number of features by default), and the number of features.
    """
    constructor_kwargs = get_constructor_kwargs(context)
    n_components = constructor_kwargs.get_const(keyword="n_components")
    if n_components is not None:
        if not isinstance(n_components, int) or isinstance(n_components, bool):
            raise GuaranteeNotImplementedError(f"IncrementalPCA requires an integer n_components, received {n_components!r}")
        return n_components
    batch_size = constructor_kwargs.get_const(keyword="batch_size")
    if batch_size is None:
        batch_size = 5 * column_count
    component_count = min(row_count, batch_size, column_count)
    return component_count
