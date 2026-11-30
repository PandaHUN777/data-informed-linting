"""
Calculates the value statistics of a column whose values are mapped one by one (e.g., by `replace`, `astype`, or
`map`). The `value_counts` of the input already holds every distinct value with its count, so mapping its keys and
re-aggregating the keys that collide gives the exact `value_counts` of the result. Missing values are not part of
`value_counts`; their count follows from the `row_count`. Each guarantee only supplies the mapping function.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import astroid.nodes as nodes
import pandas
from pandas.api.types import is_scalar

from dille.astroid_tools.static_values import resolve_static_function, resolve_static_node, resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import get_value_counts_dict

# `value_counts` treats `0.0` and `-0.0` as the same value, so a mapping that distinguishes them is not supported.
_SIGNED_ZERO_MESSAGE = "value_counts does not distinguish 0.0 from -0.0, which this mapping maps to different values"
# The properties that `MappedValueCounts.get_property` calculates.
MAPPED_VALUE_PROPERTIES = ("value_counts", "nunique", "hasna")


@dataclass(frozen=True)
class MappedValueCounts:
    """The counts of the non-missing values of a mapped column, and the number of its missing values."""

    value_counts: dict[Any, int]
    missing_count: int

    def get_property(self, property_name: str) -> Any:
        """Calculates `value_counts`, `nunique`, or `hasna`, which all exclude missing values."""
        match property_name:
            case "value_counts":
                prop = dict(self.value_counts)
            case "nunique":
                prop = len(self.value_counts)
            case "hasna":
                prop = self.missing_count > 0
            case _:
                raise ValueError(f"Mapped value counts do not determine property {property_name!r}")
        return prop


def map_value_counts(
    context: GuaranteeCalculationContext,
    *,
    node: nodes.NodeNG,
    column: Any,
    function: Callable[[Any], Any],
    maps_missing_values: bool,
) -> MappedValueCounts:
    """
    Maps every distinct value of `column` in `node` through `function`. Missing values are mapped as `math.nan` when
    `maps_missing_values` is set, and remain missing otherwise. Results that are missing count as missing values.
    """
    value_counts = get_value_counts_dict(context, node=node, column=column)
    row_count = context.state.property_resolver.get_property(node=node, property="row_count")
    input_missing_count = row_count - sum(value_counts.values())
    mapped_counts = dict()
    if input_missing_count > 0 and maps_missing_values:
        mapped_counts[math.nan] = input_missing_count
        input_missing_count = 0
    for value, count in value_counts.items():
        mapped_counts[value] = count
    mapped_value_counts = aggregate_mapped_counts(mapped_counts, function=function, missing_count=input_missing_count)
    return mapped_value_counts


def map_elementwise(
    context: GuaranteeCalculationContext,
    *,
    node: nodes.NodeNG,
    column: Any,
    mapper: nodes.NodeNG,
    na_action: str | None,
    allows_dict: bool,
) -> MappedValueCounts:
    """
    Maps the values of a column like `Series.map` and `DataFrame.map` do: through a literal dict (values without a key
    become missing), or through a statically evaluable function. With `na_action="ignore"`, missing values are not
    passed to the mapper and remain missing.
    """
    if na_action not in (None, "ignore"):
        raise ValueError(f"na_action must be 'ignore' or None, received {na_action!r}")
    mapper_value = resolve_static_node(context.state.data_tracer, node=mapper)
    if isinstance(mapper_value, nodes.Dict):
        if not allows_dict:
            raise TypeError("DataFrame.map requires a callable, received a dict")
        mapping = resolve_static_value(context.state.data_tracer, node=mapper_value)
        if any(is_missing_value(key) for key in mapping):
            raise GuaranteeNotImplementedError("Mapping missing values through a dict is not supported")
        function = _build_dict_lookup(mapping)
        # A dict maps missing values to missing values, unless it has a key for them.
        maps_missing_values = False
    else:
        function = resolve_static_function(context.state.data_tracer, node=mapper)
        maps_missing_values = na_action is None
    mapped = map_value_counts(context, node=node, column=column, function=function, maps_missing_values=maps_missing_values)
    return mapped


def _build_dict_lookup(mapping: dict[Any, Any]) -> Callable[[Any], Any]:
    def __build_dict_lookup_function(value: Any) -> Any:
        mapped_value = mapping.get(value, math.nan)
        return mapped_value

    return __build_dict_lookup_function


@dataclass(frozen=True)
class SeriesOperationResult:
    """The mapped value counts of a column after a pandas operation, and the dtype of its result."""

    mapped: MappedValueCounts
    dtype: str
    # Every distinct input value (`math.nan` for missing values) with the value it is mapped to.
    pairs: list[tuple[Any, Any]]


def apply_series_operation(
    context: GuaranteeCalculationContext,
    *,
    node: nodes.NodeNG,
    column: Any,
    operation: Callable[[pandas.Series], pandas.Series],
) -> SeriesOperationResult:
    """
    Applies an elementwise pandas operation (e.g., `astype`) to a Series of the column's distinct values, with the
    column's dtype and a missing value if the column has any. This replicates how pandas maps each value (including the
    inferred result dtype) without the column's data: the result of an elementwise operation only depends on the set of
    values and the dtype, not on how often each value occurs.
    """
    value_counts = get_value_counts_dict(context, node=node, column=column)
    row_count, dtype = context.state.property_resolver.get_properties(
        node=node, properties=["row_count", "dtype"], column_name=column
    )
    missing_count = row_count - sum(value_counts.values())
    values = list(value_counts)
    counts = list(value_counts.values())
    if missing_count > 0:
        values.append(math.nan)
        counts.append(missing_count)
    series = pandas.Series(values, dtype=object).astype(str(dtype))
    result = operation(series)
    mapped_values = result.tolist()
    zero_positions = [position for position, value in enumerate(values) if _is_float_zero(value)]
    if len(zero_positions) > 0:
        negated = pandas.Series([-values[position] for position in zero_positions], dtype=object).astype(str(dtype))
        negated_values = operation(negated).tolist()
        for position, negated_value in zip(zero_positions, negated_values):
            if not _are_same_values(mapped_values[position], negated_value):
                raise GuaranteeNotImplementedError(_SIGNED_ZERO_MESSAGE)
    pairs = list(zip(values, mapped_values))
    mapped_counts = dict()
    mapped_missing_count = 0
    for mapped_value, count in zip(mapped_values, counts):
        if is_missing_value(mapped_value):
            mapped_missing_count += count
            continue
        mapped_counts[mapped_value] = mapped_counts.get(mapped_value, 0) + count
    # `sorted` is stable, so values with equal counts keep their order.
    sorted_counts = sorted(mapped_counts.items(), key=lambda item: item[1], reverse=True)
    mapped = MappedValueCounts(value_counts=dict(sorted_counts), missing_count=mapped_missing_count)
    operation_result = SeriesOperationResult(mapped=mapped, dtype=result.dtype.name, pairs=pairs)
    return operation_result


def aggregate_mapped_counts(counts: dict[Any, int], *, function: Callable[[Any], Any], missing_count: int) -> MappedValueCounts:
    """
    Maps the keys of `counts` and sums the counts of keys that collide (e.g., `1.5` and `1.9` cast to `1`). Results
    that are missing are added to `missing_count`. The result keeps the descending-count order of `value_counts`.
    """
    mapped_counts = dict()
    mapped_missing_count = missing_count
    for value, count in counts.items():
        mapped_value = function(value)
        if _is_float_zero(value) and not _are_same_values(mapped_value, function(-value)):
            raise GuaranteeNotImplementedError(_SIGNED_ZERO_MESSAGE)
        if is_missing_value(mapped_value):
            mapped_missing_count += count
            continue
        mapped_counts[mapped_value] = mapped_counts.get(mapped_value, 0) + count
    # `sorted` is stable, so values with equal counts keep their order.
    sorted_counts = sorted(mapped_counts.items(), key=lambda item: item[1], reverse=True)
    mapped_value_counts = MappedValueCounts(value_counts=dict(sorted_counts), missing_count=mapped_missing_count)
    return mapped_value_counts


def is_missing_value(value: Any) -> bool:
    """Tests whether a scalar is a missing value (`None`, `NaN`, `pandas.NA`, or `NaT`), as `hasna` does."""
    if not is_scalar(value) and value is not None:
        # Containers (e.g., lists returned by a mapping function) are values, not missing values.
        return False
    is_missing = bool(pandas.isna(value))
    return is_missing


def _is_float_zero(value: Any) -> bool:
    is_float_zero = isinstance(value, float) and value == 0.0
    return is_float_zero


def _are_same_values(left: Any, right: Any) -> bool:
    """Tests whether two mapped values are the same value, counting missing values as the same."""
    if is_missing_value(left) and is_missing_value(right):
        # Both values are missing.
        return True
    are_same = type(left) is type(right) and left == right
    return are_same
