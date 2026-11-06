import math
from collections.abc import MutableMapping, Sequence
from numbers import Number
from typing import Any, Tuple

import astroid.nodes as nodes
import numpy
from pandas.api.types import is_numeric_dtype

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property


def no_hasna_when_input_is_valid(context: GuaranteeCalculationContext) -> bool:
    """Returns false when the input data is not completely parseable to a number."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    series = kwargs.get(keyword="arg")
    if not isinstance(series, nodes.NodeNG):
        raise TypeError("series should be a NodeNG object")
    is_parseable_to_numeric = context.state.property_resolver.get_properties(node=series, properties="is_parseable_to_numeric")
    has_na = not is_parseable_to_numeric
    return has_na


def fillna_correlation(context: GuaranteeCalculationContext) -> Any:
    """
    Correlations are calculated against every column of the frame. Filling any of
    them changes the pairing of values, which the current properties cannot model,
    so correlations are only guaranteed when no column contains missing values.
    """
    df_self = _get_fillna_self(context)
    columns = context.state.property_resolver.get_property(node=df_self, property="columns")
    if any(context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=col) for col in columns):
        raise NotImplementedError("fillna correlation is not derivable when any column contains missing values")
    correlation = inherit_property(context, data_parameter="self")
    return correlation


def fillna_moments(context: GuaranteeCalculationContext) -> Number:
    """
    Calculates the `mean`, `variance`, or `std` after filling `m` missing entries
    with the scalar `c`, by pooling the `n` non-missing entries with `m` copies of `c`.
    """
    df_self = _get_fillna_self(context)
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    if not hasna:
        prop = inherit_property(context, data_parameter="self")
        return prop
    fill_value = _get_scalar_fill_value(context)
    value_counts, shape, mean, variance = context.state.property_resolver.get_properties(
        node=df_self, properties=["value_counts", "shape", "mean", "variance"], column_name=context.target_column
    )
    non_missing = int(sum(value_counts.values))
    missing = shape[0] - non_missing
    total = non_missing + missing
    # Empty or single-value groups have no (defined) mean or variance, but contribute nothing to the pooled sums.
    mean_sum = non_missing * mean if non_missing > 0 else 0.0
    within_squared_deviations = (non_missing - 1) * variance if non_missing > 1 else 0.0
    new_mean = (mean_sum + missing * fill_value) / total
    if context.property_name == "mean":
        return new_mean
    if total < 2:
        # pandas uses `ddof=1`, which leaves the variance of a single value undefined.
        return math.nan
    squared_deviations = within_squared_deviations + missing * (fill_value - new_mean) ** 2
    if non_missing > 0:
        squared_deviations += non_missing * (mean - new_mean) ** 2
    new_variance = squared_deviations / (total - 1)
    if context.property_name == "variance":
        return new_variance
    new_std = math.sqrt(new_variance)
    return new_std


def _get_fillna_self(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    df_self = context.state.node_kwarg_resolver.get(context.node).get("self")
    if not isinstance(df_self, nodes.NodeNG):
        raise TypeError("self should be a NodeNG object")
    return df_self


def _get_scalar_fill_value(context: GuaranteeCalculationContext) -> Number:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if kwargs.get_const("limit") is not None:
        raise NotImplementedError("fillna with a limit fills an unknown subset of the missing values")
    fill_value = kwargs.get_const("value")
    if not isinstance(fill_value, Number) or isinstance(fill_value, bool):
        raise NotImplementedError(f"fillna moments require a numeric scalar fill value, received {fill_value!r}")
    return fill_value


def calculate_hasna_property(context: GuaranteeCalculationContext) -> Any:
    prop = inherit_property(context, data_parameter="self")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df_self = kwargs.get("self")
    hasna = context.state.property_resolver.get_properties(node=df_self, properties="hasna", column_name=context.target_column)
    if not hasna:
        return prop

    match (context.property_name):
        case "nunique":
            return _hasna_nunique(df_self, prop, context)
        case "value_counts":
            return _hasna_value_counts(df_self, prop, context)
        case "l2_norm":
            return _hasna_l2_norm(df_self, prop, context)
        case "min":
            return _hasna_min(df_self, prop, context)
        case "max":
            return _hasna_max(df_self, prop, context)
        case _:
            raise NotImplementedError("hasna with " + context.property_name, context)


def _hasna_nunique(df_self: nodes.NodeNG, nunique: int, context: GuaranteeCalculationContext) -> int:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    val = kwargs.get_const("value")
    value_counts = context.state.property_resolver.get_properties(
        node=df_self, properties="value_counts", column_name=context.target_column
    )
    if val not in value_counts:
        nunique += 1
    return nunique


def _hasna_value_counts(
    df_self: nodes.NodeNG, value_counts: MutableMapping, context: GuaranteeCalculationContext
) -> MutableMapping:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    val = kwargs.get_const("value")
    shape = context.state.property_resolver.get_properties(node=df_self, properties="shape", column_name=context.target_column)
    not_na = sum(value_counts)
    na_count = shape[0] - not_na
    if val in value_counts:
        value_counts[val] += na_count
    else:
        value_counts[val] = na_count
    return value_counts


def _hasna_l2_norm(df_self: nodes.NodeNG, l2_norm: float, context: GuaranteeCalculationContext) -> float:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    val = kwargs.get_const("value")
    value_counts = context.state.property_resolver.get_properties(
        node=df_self, properties="value_counts", column_name=context.target_column
    )
    not_na = sum(value_counts)
    new_l2_norm = numpy.sqrt(l2_norm + not_na * val**2)
    return new_l2_norm


def _hasna_min(_: nodes.NodeNG, mn: Number, context: GuaranteeCalculationContext) -> Number:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    val = kwargs.get_const("value")
    new_min = min(val, mn)
    return new_min


def _hasna_max(_: nodes.NodeNG, mx: Number, context: GuaranteeCalculationContext) -> Number:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    val = kwargs.get_const("value")
    new_min = max(val, mx)
    return new_min


def get_dummies_columns(context: GuaranteeCalculationContext) -> Sequence[str]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    prefix = kwargs.get_const("prefix")
    prefix_sep = kwargs.get_const("prefix_sep")
    dummy_na = kwargs.get_const("dummy_na")
    input_data = kwargs.get("data")
    if not isinstance(input_data, nodes.NodeNG):
        raise TypeError("input_data must be astroid.nodes.NodeNG")
    cols = context.state.property_resolver.get_properties(node=input_data, properties="columns")
    new_columns = list()
    for i, col in enumerate(cols):
        dtype = context.state.property_resolver.get_properties(node=input_data, properties="dtype", column_name=col)
        dtype = numpy.dtype(dtype)
        is_numeric = is_numeric_dtype(dtype)
        if is_numeric:
            new_columns.append(col)
            continue
        col_prefix = col if prefix is None else (prefix if isinstance(prefix, str) else prefix[i])
        unique_vals = context.state.property_resolver.get_properties(node=input_data, properties="unique", column_name=col)
        if not dummy_na:
            unique_vals = (ele for ele in unique_vals if not _safe_is_nan(ele))

        new_cols = [f"{col_prefix}{prefix_sep}{ele}" for ele in unique_vals]
        new_columns.extend(new_cols)
    return new_columns


def _safe_is_nan(ele: Any) -> bool:
    try:
        isnan = numpy.isnan(ele)
        return isnan
    except Exception:
        return False


def get_dummies_shape(context: GuaranteeCalculationContext) -> Tuple[int, int]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    input_data = kwargs.get("data")
    if not isinstance(input_data, nodes.NodeNG):
        raise TypeError("input_data but be astroid.nodes.NodeNG")
    rows = context.state.property_resolver.get_properties(node=input_data, properties="shape")
    rows = rows[0]
    cols = get_dummies_columns(context)
    cols = len(cols)
    shape = (rows, cols)
    return shape


def _get_property_from_old_col(context: GuaranteeCalculationContext, prop_name: str) -> Any:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    input_data = kwargs.get("data")
    if not isinstance(input_data, nodes.NodeNG):
        raise TypeError("input_data must be astroid.nodes.NodeNG")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    prefix = kwargs.get_const("prefix")
    prefix_sep = kwargs.get_const("prefix_sep")
    if context.target_column is None:
        raise TypeError("context.target_column cannot be None")
    old_col = context.target_column.split(prefix_sep)
    old_col = old_col[0]
    if isinstance(prefix, str):
        target_col = old_col
        raise NotImplementedError("_get_property_from_old_col where prefix is a string")
    else:
        old_cols = context.state.property_resolver.get_properties(node=input_data, properties="columns")
        if prefix is not None:
            col_idx = None
            for i, c in enumerate(prefix):
                if c == old_col:
                    col_idx = i
                    break
            col_idx = int(old_col)
            target_col = old_cols[col_idx]
        else:
            target_col = old_col
    prop = context.state.property_resolver.get_properties(node=input_data, properties=prop_name, column_name=target_col)
    return prop


def _is_dummied_target_column(context: GuaranteeCalculationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    target = kwargs.get("data")
    cols = context.state.property_resolver.get_properties(node=target, properties="columns")
    # TODO: Technically its possible to have a dummy output variable match a column
    # in the original dataset, but I'm ignoring that for now.
    is_dummied = context.target_column not in cols
    return is_dummied


def get_dummies_mean(context: GuaranteeCalculationContext) -> float:
    is_dummied = _is_dummied_target_column(context)
    if not is_dummied:
        kwargs = context.state.node_kwarg_resolver.get(context.node)
        target = kwargs.get("data")
        if not isinstance(target, nodes.NodeNG):
            raise TypeError("target must be astroid.nodes.NodeNG")
        prop = context.state.property_resolver.get_properties(
            node=target, properties=context.property_name, column_name=context.target_column
        )
        return prop

    if context.target_column is None:
        raise TypeError("context.target_column cannot be None")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    prefix_sep = kwargs.get_const("prefix_sep")
    if not isinstance(prefix_sep, str):
        raise TypeError("prefix_sep must be a string")
    target_val = context.target_column.split(prefix_sep)
    target_val = prefix_sep.join(target_val[1:])
    unique = _get_property_from_old_col(context, "unique")
    value_count = _get_property_from_old_col(context, "value_counts")
    total = sum(value_count.values)
    mean = 0
    for col, count in zip(unique, value_count.values):
        if col == target_val:
            mean = count
            break
    mean /= total
    return mean


def dataframe_drop_columns(context: GuaranteeCalculationContext):
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    ds_name = kwargs.get("self")
    if not isinstance(ds_name, nodes.NodeNG):
        raise TypeError("ds_name is not `nodes.NodeNG`")
    orig_cols = context.state.property_resolver.get_properties(node=ds_name, properties="columns")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    dropped_cols = kwargs.get_const("columns")
    if dropped_cols is None:
        return orig_cols
    dropped_cols = set(dropped_cols)
    new_cols = [col for col in orig_cols if col not in dropped_cols]
    return new_cols


def dropna_nunique(context: GuaranteeCalculationContext):
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df_name = kwargs.get("self")
    if not isinstance(df_name, nodes.NodeNG):
        raise TypeError("df_name must be astroid.nodes.NodeNG")
    hasna, nunique = context.state.property_resolver.get_properties(node=df_name, properties=["hasna", "nunique"])
    if hasna:
        nunique -= 1
    return nunique


def dropna_value_counts(context: GuaranteeCalculationContext):
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df_name = kwargs.get("self")
    if not isinstance(df_name, nodes.NodeNG):
        raise TypeError("df_name must be astroid.nodes.NodeNG")
    hasna, value_counts = context.state.property_resolver.get_properties(node=df_name, properties=["hasna", "value_counts"])
    if hasna:
        del value_counts[None]
    return value_counts


def dropna_rows(context: GuaranteeCalculationContext):
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df_name = kwargs.get("self")
    if not isinstance(df_name, nodes.NodeNG):
        raise TypeError("df_name must be astroid.nodes.NodeNG")
    hasna, value_counts, shape = context.state.property_resolver.get_properties(
        node=df_name, properties=["hasna", "value_counts", "shape"]
    )
    if hasna:
        shape = (shape[0], shape[1] - value_counts[None])
    if context.property_name not in {"row_count", "shape"}:
        raise NotImplementedError(f"Cannot perform dropna_rows for property {context.property_name}")
    if context.property_name == "row_count":
        return shape[1]
    return shape
