"""
Helpers that guarantees of several libraries share to calculate the index properties (`index_lineage` and `index_name`)
of their results, and the statistics of columns whose rows are aligned by index. The concepts that these helpers build
on are in `dille.guarantees.calculators.index_lineage`.
"""

from collections.abc import Hashable
from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_LINEAGE,
    INDEX_NAME,
    IndexLineage,
    Range,
    RowMapping,
    get_origin,
    resolve_index_lineage,
    resolve_index_name,
    subset_of,
)
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import get_value_counts_dict
from dille.util.check_type import check_type

# The statistics of a column that `calculate_aligned_column_property` calculates.
_ALIGNED_COLUMN_PROPERTIES = ("nunique", "value_counts", "hasna")


def inherit_index_property(context: GuaranteeCalculationContext, *, data: nodes.NodeNG) -> Any:
    """Calculates the `index_lineage` or `index_name` of a result that keeps the index of `data`."""
    if context.property_name == INDEX_LINEAGE:
        lineage = resolve_index_lineage(context, node=data)
        return lineage
    if context.property_name == INDEX_NAME:
        name = resolve_index_name(context, node=data)
        return name
    raise ValueError(f"{context.property_name!r} is not an index property")


def subset_index_property(context: GuaranteeCalculationContext, *, data: nodes.NodeNG) -> Any:
    """Calculates the `index_lineage` or `index_name` of a result that keeps a subset of the rows of `data`."""
    if context.property_name == INDEX_LINEAGE:
        parent = resolve_index_lineage(context, node=data)
        lineage = subset_of(parent, origin=get_origin(context))
        return lineage
    if context.property_name == INDEX_NAME:
        # Selecting rows keeps the name of the index.
        name = resolve_index_name(context, node=data)
        return name
    raise ValueError(f"{context.property_name!r} is not an index property")


def fresh_index_property(context: GuaranteeCalculationContext) -> Any:
    """
    Calculates the `index_lineage` or `index_name` of a result with a new default index: `Range(row_count)`, which
    raises if the `row_count` of the result is not derivable, and no name.
    """
    if context.property_name == INDEX_LINEAGE:
        lineage = get_fresh_range(context)
        return lineage
    if context.property_name == INDEX_NAME:
        # A default `RangeIndex` has no name.
        return None
    raise ValueError(f"{context.property_name!r} is not an index property")


def get_fresh_range(context: GuaranteeCalculationContext) -> IndexLineage:
    """Describes a new default index of the result of the current call, which has one entry per row."""
    row_count = _get_output_row_count(context)
    lineage = Range(length=row_count)
    return lineage


def _get_output_row_count(context: GuaranteeCalculationContext) -> int:
    """Resolves the `row_count` of the result of the current call, which raises if it is not derivable."""
    output = _get_result_name(context.node, output_idx=context.output_idx)
    row_count = context.state.property_resolver.get_property(node=output, property="row_count", prop_type=int)
    return row_count


def _get_result_name(node: nodes.NodeNG, *, output_idx: int | None) -> nodes.AssignName:
    """
    Returns the name that the result of a call is assigned to (for calls with several results, the name of the result at
    `output_idx`). The preprocessing assigns the result of every call to a name, through which the property resolver
    resolves the properties of the result.
    """
    statement = node.parent
    if not isinstance(statement, nodes.Assign | nodes.AnnAssign) or statement.value is not node:
        raise ValueError(f"The result of `{node.as_string()}` is not assigned to a name")
    target = statement.targets[0] if isinstance(statement, nodes.Assign) else statement.target
    if isinstance(target, nodes.Tuple | nodes.List):
        if output_idx is None:
            raise ValueError(f"The results of `{node.as_string()}` are unpacked, so an output_idx is required")
        target = target.elts[output_idx]
    result_name = check_type(target, nodes.AssignName)
    return result_name


def is_unique_column(context: GuaranteeCalculationContext, *, frame: nodes.NodeNG, column: Hashable) -> bool:
    """
    Tests whether the values of a column of `frame` are provably unique and never missing, so that they can serve as a
    tracked index (e.g., as the key of `set_index`). Resolving the properties of the column raises if they are not
    derivable.

    Besides `nunique == row_count`, the value counts must sum to `row_count`. Under the sampling design decision, the
    statistics of a sample describe the sampled population, so `nunique` alone can coincide with the size of a sample of
    a column with duplicates. The value counts rule this out, except for a sample of the population's size drawn with
    replacement after a new index was set (e.g., `resample(df).reset_index(drop=True)`), whose statistics are those of
    the population.
    """
    resolver = context.state.property_resolver
    row_count = resolver.get_property(node=frame, property="row_count", prop_type=int)
    # Some calculations return NumPy booleans, so the value is converted rather than compared by identity.
    has_missing_values = bool(resolver.get_property(node=frame, property="hasna", column_name=column))
    nunique = resolver.get_property(node=frame, property="nunique", column_name=column)
    value_counts = get_value_counts_dict(context, node=frame, column=column)
    is_unique = not has_missing_values and nunique == row_count and sum(value_counts.values()) == row_count
    return is_unique


def calculate_aligned_column_property(
    context: GuaranteeCalculationContext, *, data: nodes.NodeNG, column: str, mapping: RowMapping
) -> Any:
    """
    Calculates `nunique`, `value_counts`, or `hasna` of a column of a result that aligns rows by index, which holds the
    values of `column` of the input `data`, whose rows map to the rows of the result as `mapping` describes:

    - `value_counts` and `nunique` are kept if the mapping is injective (every row of the input appears exactly once);
      added rows are missing values, which are not counted.
    - `hasna` follows from the missing values of the input, and from whether rows are dropped or added.
    """
    property_name = context.property_name
    if property_name not in _ALIGNED_COLUMN_PROPERTIES:
        raise ValueError(f"The statistic {property_name!r} of an aligned column is not supported")
    if property_name == "hasna":
        # TODO: Some calculations return NumPy booleans, so the value is converted before comparing it by identity (#76).
        input_hasna = bool(context.state.property_resolver.get_property(node=data, property="hasna", column_name=column))
        hasna = _calculate_aligned_hasna(context, input_hasna=input_hasna, mapping=mapping)
        return hasna
    if mapping.is_injective is not True:
        raise GuaranteeNotDerivableError(
            context, reason="Which rows of this column remain depends on indexes that are not known to be related"
        )
    prop = context.state.property_resolver.get_property(node=data, property=property_name, column_name=column)
    return prop


def _calculate_aligned_hasna(context: GuaranteeCalculationContext, *, input_hasna: bool, mapping: RowMapping) -> bool:
    if mapping.is_surjective is False:
        # The rows that the input lacks are missing values.
        return True
    if input_hasna and mapping.is_injective is True:
        # Every row of the input, including those with missing values, remains.
        return True
    if not input_hasna and mapping.is_surjective is True:
        # Every row of the result comes from the input (possibly repeated), which has no missing values.
        return False
    raise GuaranteeNotDerivableError(
        context, reason="Whether missing values remain or are added depends on indexes that are not known to be related"
    )
