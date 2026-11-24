"""
Guarantees of `DataFrame.query`, which keeps the rows for which a boolean expression holds. Design decision (sampling)
does not apply: `query` is a deterministic filter on the data.
"""

from typing import Any

import astroid
import astroid.nodes as nodes

from dille.astroid_tools.static_values import evaluate_static_expression
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import subset_index_property
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self
from dille.guarantees.util import get_value_counts_dict

_QUERY_ENDPOINTS = get_method_endpoints(method="query")
_FILTERED_COUNT_PROPERTIES = ("nunique", "value_counts")


@multi_guarantee(
    guarantee_id="DF-0061",
    api_endpoints=_QUERY_ENDPOINTS,
    applies_to=("columns", "column_count", "dtype"),
)
def dataframe_query_structure(context: GuaranteeCalculationContext) -> Any:
    """Removing rows never changes the columns or their dtypes."""
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="DF-0062",
    api_endpoints=_QUERY_ENDPOINTS,
    applies_to=_FILTERED_COUNT_PROPERTIES,
    precondition=lambda context: not _references_other_columns(context),
)
def dataframe_query_counts_of_filtered_column(context: GuaranteeCalculationContext) -> Any:
    """
    A predicate on the target column alone keeps exactly the rows whose value satisfies it, so the counts follow from
    evaluating the predicate on the `value_counts` keys. Missing values are not counted either way.
    """
    predicate = _parse_query(context)
    if predicate is None:
        # A computed query string, or pandas syntax that is not Python (e.g., `@variable`), cannot be inferred.
        raise ValueError("The query expression is not statically evaluable")
    df_self = get_self(context)
    value_counts = get_value_counts_dict(context, node=df_self, column=context.target_column)
    filtered_counts = dict()
    for value, count in value_counts.items():
        variables = dict([(str(context.target_column), value)])
        holds = evaluate_static_expression(context.state.data_tracer, node=predicate, variables=variables)
        if holds:
            filtered_counts[value] = count
    if context.property_name == "nunique":
        nunique = len(filtered_counts)
        return nunique
    return filtered_counts


@multi_non_derivable_guarantee(
    guarantee_id="DF-0066",
    api_endpoints=_QUERY_ENDPOINTS,
    applies_to=_FILTERED_COUNT_PROPERTIES,
    precondition=lambda context: _references_other_columns(context),
    reason="Rows are kept by a per-row predicate, so the remaining values depend on the joint distribution",
)
def dataframe_query_counts() -> None:
    """The predicate involves other columns than the target column."""


@multi_guarantee(
    guarantee_id="DF-0093",
    api_endpoints=_QUERY_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_query_index(context: GuaranteeCalculationContext) -> Any:
    """A query keeps the rows that match it, with their index entries."""
    index_property = subset_index_property(context, data=get_self(context))
    return index_property


def _references_other_columns(context: GuaranteeCalculationContext) -> bool:
    """Tests whether the query expression references a column other than the target column."""
    predicate = _parse_query(context)
    if predicate is None:
        # An expression that cannot be analyzed is not claimed to be non-derivable.
        return False
    names = {name.name for name in predicate.nodes_of_class(nodes.Name)}
    if isinstance(predicate, nodes.Name):
        names.add(predicate.name)
    other_names = {name for name in names if name != str(context.target_column)}
    references_other_columns = len(other_names) > 0
    return references_other_columns


def _parse_query(context: GuaranteeCalculationContext) -> nodes.NodeNG | None:
    """Parses a constant query string as a Python expression, or returns `None` (e.g., for backtick-quoted names)."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    try:
        expression = kwargs.get_const(keyword="expr")
    except NotImplementedError:
        # The query string is computed at runtime.
        return None
    if not isinstance(expression, str):
        # Only string expressions are parsed.
        return None
    try:
        predicate = astroid.extract_node(expression)
    except (astroid.AstroidSyntaxError, ValueError):
        # pandas extends the Python syntax (e.g., `@variable` and backtick-quoted names).
        return None
    return predicate
