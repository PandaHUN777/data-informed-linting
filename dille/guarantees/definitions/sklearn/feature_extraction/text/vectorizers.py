"""
Guarantees of the text vectorizers `CountVectorizer` and `TfidfVectorizer`, whose output columns are the terms of
their vocabulary. Without a fixed `vocabulary`, the vocabulary is learned from the tokens of the fitted text.
"""

from typing import Any

from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, NoIndex
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import select_target_columns

_MODULE = "sklearn.feature_extraction.text"
_ENDPOINTS = tuple(
    f"{_MODULE}.{vectorizer}.{method}"
    for vectorizer in ("CountVectorizer", "TfidfVectorizer")
    for method in ("fit_transform", "transform")
)


@multi_guarantee(
    guarantee_id="VEC-0001",
    api_endpoints=_ENDPOINTS,
    applies_to=("columns", "column_count"),
    precondition=lambda context: _has_fixed_vocabulary(context),
)
def vectorizer_fixed_vocabulary(context: GuaranteeCalculationContext) -> Any:
    """
    With a fixed `vocabulary`, the columns are its terms, ordered by their index (a dict maps terms to indices; a list
    gives the terms in order), like `get_feature_names_out()`.
    """
    constructor_kwargs = get_constructor_kwargs(context)
    vocabulary_node = constructor_kwargs.get_node(keyword="vocabulary")
    vocabulary = resolve_static_value(context.state.data_tracer, node=vocabulary_node)
    if isinstance(vocabulary, dict):
        columns = [term for term, _ in sorted(vocabulary.items(), key=lambda item: item[1])]
    elif isinstance(vocabulary, list | tuple):
        columns = list(vocabulary)
    else:
        # E.g., a set, whose terms scikit-learn orders by their iteration order, which is not resolved.
        raise GuaranteeNotImplementedError(f"Unsupported vocabulary {vocabulary!r}")
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    target_columns = select_target_columns(context, columns)
    return target_columns


@multi_non_derivable_guarantee(
    guarantee_id="VEC-0002",
    api_endpoints=_ENDPOINTS,
    applies_to=("columns", "column_count"),
    precondition=lambda context: not _has_fixed_vocabulary(context),
    reason="The output columns are the vocabulary, which depends on the tokens in the text",
)
def vectorizer_learned_vocabulary() -> None:
    """`transform` uses the vocabulary of the fit call, which is learned from its text."""


@multi_guarantee(
    guarantee_id="VEC-0003",
    api_endpoints=_ENDPOINTS,
    applies_to=(INDEX_LINEAGE,),
)
def vectorizer_index(context: GuaranteeCalculationContext) -> NoIndex:
    """A vectorizer returns a sparse matrix, which has no index (`set_output` cannot wrap it)."""
    lineage = NoIndex()
    return lineage


def _has_fixed_vocabulary(context: GuaranteeCalculationContext) -> bool:
    constructor_kwargs = get_constructor_kwargs(context)
    has_vocabulary = is_given(constructor_kwargs, keyword="vocabulary")
    return has_vocabulary
