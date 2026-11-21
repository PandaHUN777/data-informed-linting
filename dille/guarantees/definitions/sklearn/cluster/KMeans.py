"""
Guarantees of `sklearn.cluster.KMeans.fit_predict`, which returns the cluster label of every sample as a 1-D array.
Like a DataFrame of that array, its single column is labelled `0`.
"""

from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import select_target_columns

_ENDPOINT = "sklearn.cluster.KMeans.fit_predict"
_LABEL_COLUMN = 0


@guarantee(
    guarantee_id="KM-0001",
    api_endpoint=_ENDPOINT,
    applies_to=("columns", "column_count", "row_count", "shape", "hasna"),
)
def kmeans_labels_structure(context: GuaranteeCalculationContext) -> Any:
    """The labels form a single column with one label per sample; KMeans rejects missing values (scikit-learn 1.7)."""
    columns = [_LABEL_COLUMN]
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        # The labels are a 1-D array.
        return 1
    if context.property_name == "hasna":
        # Missing values are rejected before clustering.
        return False
    data = _get_input(context)
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    if context.property_name == "row_count":
        return row_count
    shape = (row_count,)
    return shape


@guarantee(
    guarantee_id="KM-0002",
    api_endpoint=_ENDPOINT,
    applies_to=("nunique",),
)
def kmeans_labels_nunique(context: GuaranteeCalculationContext) -> int:
    """
    KMeans relocates the centers of empty clusters, so every cluster gets a sample when there are at least `n_clusters`
    distinct samples. That is certain when some feature has at least `n_clusters` distinct values; otherwise, the number
    of distinct samples depends on the joint distribution of the features.
    """
    constructor_kwargs = get_constructor_kwargs(context)
    n_clusters = constructor_kwargs.get_const(keyword="n_clusters")
    if not isinstance(n_clusters, int) or isinstance(n_clusters, bool):
        raise GuaranteeNotImplementedError(f"KMeans guarantees require an integer n_clusters, received {n_clusters!r}")
    data = _get_input(context)
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    if row_count < n_clusters:
        raise ValueError(f"n_samples={row_count} should be >= n_clusters={n_clusters}")
    columns = context.state.property_resolver.get_property(node=data, property="columns")
    # If any feature has more than n_clusters unique values, we are certain there will be 8 unique outcomes.
    # We don't know this for sure if they're all less than that as they might be the same for which the operation
    # returns fewer unique values.
    has_enough_distinct_values = any(
        context.state.property_resolver.get_property(node=data, property="nunique", column_name=column) >= n_clusters
        for column in columns
    )
    if not has_enough_distinct_values:
        raise GuaranteeNotDerivableError(
            context, reason="The number of distinct samples depends on the joint distribution of the features"
        )
    return n_clusters


def _get_input(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get(keyword="X", obj_type=nodes.NodeNG)
    return data
