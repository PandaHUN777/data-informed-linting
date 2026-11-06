import math
from dataclasses import dataclass
from numbers import Number
from typing import Any, Literal

import astroid.nodes as nodes
import numpy
import pandas
from pandas.api.types import is_numeric_dtype, is_scalar, pandas_dtype

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.subscript import is_series_subscript

_DUMMIES_ENCODED_DTYPES = ("object", "string", "str")
_DUMMIES_UNSUPPORTED_DTYPES = ("category",)
_DUMMIES_DEFAULT_DTYPE = "bool"
_DROPNA_AXES = (0, "index", "rows")
_DROPNA_STRUCTURE_PROPERTIES = ("columns", "column_count")


def no_hasna_when_input_is_valid(context: GuaranteeCalculationContext) -> bool:
    """Returns false when the input data is not completely parseable to a number."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    series = kwargs.get_node(keyword="arg")
    is_parseable_to_numeric = context.state.property_resolver.get_property(node=series, property="is_parseable_to_numeric")
    has_na = not is_parseable_to_numeric
    return has_na


def fillna_hasna(context: GuaranteeCalculationContext) -> bool:
    """Missing values are only guaranteed to be removed when all of them are filled with a non-missing scalar."""
    df_self = _get_fillna_self(context)
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    if not hasna:
        # Filling missing values cannot introduce missing values.
        return False
    # This raises an exception when we don't know, thus silencing a potential violation.
    _ = _get_scalar_fill_value(context, require_numeric=False)
    # Every missing value is replaced by the validated, non-missing fill value.
    return False


def fillna_correlation(context: GuaranteeCalculationContext) -> Any:
    """
    Correlations are calculated against every column of the frame. Filling any of
    them changes the pairing of values, which the current properties cannot model,
    so correlations are only guaranteed when no column contains missing values.
    """
    df_self = _get_fillna_self(context)
    # Every column is checked, not only the target column, as the target is correlated against all of them.
    columns = context.state.property_resolver.get_property(node=df_self, property="columns", prop_type=list[str])
    any_col_hasna = any(
        context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=col, prop_type=bool)
        for col in columns
    )
    if any_col_hasna:
        raise NotImplementedError("fillna correlation is not derivable when any column contains missing values")
    correlation = inherit_property(context, data_parameter="self")
    return correlation


def fillna_moments(context: GuaranteeCalculationContext) -> float:
    """
    Calculates the `mean`, `variance`, or `std` after filling `m` missing entries
    with the scalar `c`, by pooling the `n` non-missing entries with `m` copies of `c`.
    """
    df_self = _get_fillna_self(context)
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    if not hasna:
        prop = inherit_property(context, data_parameter="self")
        return prop
    fill_value = _get_scalar_fill_value(context, require_numeric=True)
    _require_numeric_column(context, node=df_self, column=context.target_column)
    value_counts, shape, mean, variance = context.state.property_resolver.get_properties(
        node=df_self,
        properties=["value_counts", "shape", "mean", "variance"],
        column_name=context.target_column,
    )
    total = shape[0]
    non_missing = sum(value_counts.values())
    missing = total - non_missing

    # Empty or single-value groups have no (defined) mean or variance, but contribute nothing to the pooled sums.
    mean_sum = non_missing * mean if non_missing > 0 else 0.0
    new_mean = (mean_sum + missing * fill_value) / total
    if context.property_name == "mean":
        return new_mean

    if total < 2:
        # pandas uses `ddof=1`, which leaves the variance of a single value undefined.
        return math.nan

    within_squared_deviations = (non_missing - 1) * variance if non_missing > 1 else 0.0
    squared_deviations = within_squared_deviations + missing * (fill_value - new_mean) ** 2
    if non_missing > 0:
        squared_deviations += non_missing * (mean - new_mean) ** 2
    new_variance = squared_deviations / (total - 1)
    if context.property_name == "variance":
        return new_variance
    new_std = math.sqrt(new_variance)
    return new_std


def calculate_hasna_property(context: GuaranteeCalculationContext) -> Any:
    """
    Calculates `nunique`, `value_counts`, `l2_norm`, `min`, or `max` after filling the missing values of the target
    column with a scalar. These input properties exclude missing values, so the filled entries are added to them.
    """
    df_self = _get_fillna_self(context)
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    if not hasna:
        prop = inherit_property(context, data_parameter="self")
        return prop

    match context.property_name:
        case "nunique":
            prop = _fillna_nunique(context, df_self=df_self)
        case "value_counts":
            prop = _fillna_value_counts(context, df_self=df_self)
        case "l2_norm":
            prop = _fillna_l2_norm(context, df_self=df_self)
        case "min" | "max":
            prop = _fillna_extremum(context, df_self=df_self)
        case _:
            raise NotImplementedError(f"fillna does not support property {context.property_name}")
    return prop


def _get_fillna_self(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    """
    Returns the `self` parameter from the current `fillna` call.
    Raises a type error if it's not a `NodeNG` object.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df_self = kwargs.get_node(keyword="self", node_type=nodes.NodeNG)
    return df_self


def _get_scalar_fill_value(context: GuaranteeCalculationContext, *, require_numeric: bool) -> Any:
    """Returns the scalar that replaces every missing value, or raises when the fill is not statically known."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if not kwargs.is_default_kwarg("limit") and kwargs.get_const("limit") is not None:
        raise NotImplementedError("fillna with a limit fills an unknown subset of the missing values")
    # NOTE: This currently raises an exception when the specified fill value is, e.g., `float("nan")` or `numpy.nan`,
    # meaning we miss these edge cases (then again, at that point the coder _really_ wants the missing data to be missing).
    fill_value = kwargs.get_const("value")
    if fill_value is None or not is_scalar(fill_value) or pandas.isna(fill_value):
        raise NotImplementedError(f"fillna guarantees require a non-missing scalar fill value, received {fill_value!r}")
    if require_numeric and (not isinstance(fill_value, Number) or isinstance(fill_value, bool)):
        raise NotImplementedError(f"fillna statistics require a numeric fill value, received {fill_value!r}")
    return fill_value


def _fillna_nunique(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG) -> int:
    """The fill value adds one distinct value, unless the column already contains it."""
    fill_value = _get_scalar_fill_value(context, require_numeric=False)
    nunique = context.state.property_resolver.get_property(node=df_self, property="nunique", column_name=context.target_column)
    value_counts = _get_value_counts_dict(context, node=df_self, column=context.target_column)
    filled_nunique = nunique if fill_value in value_counts else nunique + 1
    return filled_nunique


def _fillna_value_counts(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG) -> dict[Any, int]:
    """Every missing value becomes the fill value, so the missing count is added to the fill value's count."""
    fill_value = _get_scalar_fill_value(context, require_numeric=False)
    value_counts = _get_value_counts_dict(context, node=df_self, column=context.target_column)
    missing_count = _get_missing_count(context, node=df_self, column=context.target_column)
    value_counts[fill_value] = value_counts.get(fill_value, 0) + missing_count
    # Keeps the descending-count order of `Series.value_counts`; `sorted` is stable, so ties keep their order.
    filled_value_counts = dict(sorted(value_counts.items(), key=lambda item: item[1], reverse=True))
    return filled_value_counts


def _fillna_l2_norm(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG) -> float:
    fill_value = _get_scalar_fill_value(context, require_numeric=True)
    _require_numeric_column(context, node=df_self, column=context.target_column)
    l2_norm = context.state.property_resolver.get_property(node=df_self, property="l2_norm", column_name=context.target_column)
    missing_count = _get_missing_count(context, node=df_self, column=context.target_column)
    new_l2_norm = math.sqrt(l2_norm**2 + missing_count * fill_value**2)
    return new_l2_norm


def _fillna_extremum(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG) -> Number:
    fill_value = _get_scalar_fill_value(context, require_numeric=True)
    _require_numeric_column(context, node=df_self, column=context.target_column)
    extremum = context.state.property_resolver.get_property(
        node=df_self, property=context.property_name, column_name=context.target_column
    )
    if pandas.isna(extremum):
        # Every value is missing, so every value becomes the fill value.
        new_extremum = fill_value
        return new_extremum
    select_extremum = min if context.property_name == "min" else max
    new_extremum = select_extremum(fill_value, extremum)
    return new_extremum


def _require_numeric_column(context: GuaranteeCalculationContext, *, node: nodes.NodeNG, column: str | None) -> None:
    """Numeric properties of non-numeric columns are calculated on label-encoded values, which a fill changes."""
    dtype = context.state.property_resolver.get_property(node=node, property="dtype", column_name=column)
    if not is_numeric_dtype(pandas_dtype(dtype)):
        raise NotImplementedError(f"Expected a numeric column, received dtype {dtype}")


def _get_missing_count(context: GuaranteeCalculationContext, *, node: nodes.NodeNG, column: str | None) -> int:
    """`value_counts` excludes missing values, so the rows it does not count are missing."""
    row_count, value_counts = context.state.property_resolver.get_properties(
        node=node, properties=["row_count", "value_counts"], column_name=column
    )
    missing_count = row_count - sum(value_counts.values())
    return missing_count


def _get_value_counts_dict(context: GuaranteeCalculationContext, *, node: nodes.NodeNG, column: Any) -> dict[Any, int]:
    """
    Returns a copy of the `value_counts` property, a dictionary from each non-missing value to its count, which the
    caller may modify without changing the cached property.
    """
    value_counts = context.state.property_resolver.get_property(node=node, property="value_counts", column_name=column)
    value_counts_dict = dict(value_counts)
    return value_counts_dict


def get_dummies_structure(context: GuaranteeCalculationContext) -> Any:
    """Calculates the `columns`, `column_count`, `row_count`, or `shape` of a `pandas.get_dummies` result."""
    if context.property_name not in {"columns", "column_count", "row_count", "shape"}:
        raise ValueError(f"get_dummies structure does not support property {context.property_name}")
    data = _get_dummies_data(context)
    layout = _get_dummies_layout(context, data=data)
    columns = [output_column.name for output_column in layout]
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    if context.property_name == "columns":
        if context.target_column is None:
            return columns
        _get_dummies_output_column(context, layout=layout)
        # Mirrors the `columns` shadow property, which only reports the requested column.
        target_columns = [context.target_column]
        return target_columns
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    if context.property_name == "row_count":
        return row_count
    if context.target_column is None:
        shape = (row_count, len(columns))
        return shape
    _get_dummies_output_column(context, layout=layout)
    shape = (row_count,)
    return shape


def get_dummies_column_property(context: GuaranteeCalculationContext) -> Any:
    """
    Calculates a property of a column of a `pandas.get_dummies` result. Columns that are not encoded are passed
    through unchanged; an indicator column is calculated from how often its value occurs in its source column.
    """
    data = _get_dummies_data(context)
    layout = _get_dummies_layout(context, data=data)
    output_column = _get_dummies_output_column(context, layout=layout)
    if output_column.kind == "passthrough":
        prop = context.state.property_resolver.get_property(
            node=data, property=context.property_name, column_name=output_column.source
        )
        return prop
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    indicator_count = _get_indicator_count(context, data=data, output_column=output_column, row_count=row_count)
    prop = _calculate_indicator_property(context, indicator_count=indicator_count, row_count=row_count)
    return prop


def get_dummies_correlation(context: GuaranteeCalculationContext) -> dict[Any, float]:
    """
    Calculates the `pearson`, `spearman`, or `kendall` correlations of a `pandas.get_dummies` column against every
    result column. The indicators of one source column are mutually exclusive, so their correlations follow from the
    value counts; for binary columns, the three coefficients coincide. Correlations against columns of other sources
    are not derivable, so these are only supported when the result encodes a single column and passes none through.
    """
    data = _get_dummies_data(context)
    layout = _get_dummies_layout(context, data=data)
    output_column = _get_dummies_output_column(context, layout=layout)
    if all(column.kind == "passthrough" for column in layout):
        # Nothing is encoded, so the result equals the input.
        prop = context.state.property_resolver.get_property(
            node=data, property=context.property_name, column_name=output_column.source
        )
        return prop
    sources = {column.source for column in layout}
    if len(sources) != 1 or any(column.kind == "passthrough" for column in layout):
        raise NotImplementedError("Correlations between indicators and columns of other sources are not derivable")
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    indicator_counts = {
        column.name: _get_indicator_count(context, data=data, output_column=column, row_count=row_count) for column in layout
    }
    target_count = indicator_counts[output_column.name]
    correlation = dict()
    for column in layout:
        correlation[column.name] = _indicator_correlation(
            target_count,
            indicator_counts[column.name],
            row_count,
            is_same_indicator=column.name == output_column.name,
        )
    return correlation


@dataclass(frozen=True)
class _DummiesOutputColumn:
    """
    A column of a `pandas.get_dummies` result: an unchanged input column (`passthrough`), or an indicator of a
    `value` of its `source` column, or of its missing values (`missing`).
    """

    name: Any
    source: Any
    kind: Literal["passthrough", "value", "missing"]
    value: Any


def _get_dummies_data(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node("data")
    shape = context.state.property_resolver.get_property(node=data, property="shape")
    if len(shape) != 2 or is_series_subscript(context, node=data):
        raise NotImplementedError("get_dummies guarantees support only DataFrame inputs")
    return data


def _get_dummies_layout(context: GuaranteeCalculationContext, *, data: nodes.NodeNG) -> list[_DummiesOutputColumn]:
    """
    Mirrors how `pandas.get_dummies` builds its result: the columns that are not encoded, in their input order,
    followed by the indicators of every encoded column.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if kwargs.get_const("sparse"):
        raise NotImplementedError("get_dummies guarantees do not support sparse results")
    prefix_sep = kwargs.get_const("prefix_sep")
    if not isinstance(prefix_sep, str):
        raise NotImplementedError(f"get_dummies guarantees require a single string prefix_sep, received {prefix_sep!r}")
    input_columns = list(context.state.property_resolver.get_property(node=data, property="columns"))
    encoded_columns = _get_dummies_encoded_columns(context, data=data, input_columns=input_columns)
    prefixes = _get_dummies_prefixes(context, encoded_columns=encoded_columns)
    layout = [
        _DummiesOutputColumn(name=column, source=column, kind="passthrough", value=None)
        for column in input_columns
        if column not in encoded_columns
    ]
    for column, prefix in zip(encoded_columns, prefixes):
        indicators = _get_dummies_indicators(context, data=data, column=column, prefix=prefix, prefix_sep=prefix_sep)
        layout.extend(indicators)
    names = [output_column.name for output_column in layout]
    if len(set(names)) != len(names):
        raise NotImplementedError("get_dummies guarantees do not support duplicate column labels")
    return layout


def _get_dummies_encoded_columns(
    context: GuaranteeCalculationContext, *, data: nodes.NodeNG, input_columns: list[Any]
) -> list[Any]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    requested_columns = _get_const_or_sequence(kwargs, keyword="columns")
    if requested_columns is None:
        encoded_dtypes = list(_DUMMIES_ENCODED_DTYPES)
        encoded_dtypes.extend(_DUMMIES_UNSUPPORTED_DTYPES)
        encoded_columns = [
            column for column in input_columns if _get_column_dtype(context, node=data, column=column) in encoded_dtypes
        ]
    elif isinstance(requested_columns, list):
        unknown_columns = [column for column in requested_columns if column not in input_columns]
        if len(unknown_columns) > 0:
            raise KeyError(f"get_dummies columns {unknown_columns!r} are not part of the input")
        encoded_columns = requested_columns
    else:
        raise TypeError(f"get_dummies requires a list-like `columns`, received {requested_columns!r}")
    for column in encoded_columns:
        if _get_column_dtype(context, node=data, column=column) in _DUMMIES_UNSUPPORTED_DTYPES:
            raise NotImplementedError("get_dummies of a categorical column includes unused categories, which are unknown")
    return encoded_columns


def _get_column_dtype(context: GuaranteeCalculationContext, *, node: nodes.NodeNG, column: Any) -> str:
    dtype = context.state.property_resolver.get_property(node=node, property="dtype", column_name=column)
    dtype_name = str(dtype)
    return dtype_name


def _get_dummies_prefixes(context: GuaranteeCalculationContext, *, encoded_columns: list[Any]) -> list[Any]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    prefix = _get_const_or_sequence(kwargs, keyword="prefix")
    if prefix is None:
        prefixes = list(encoded_columns)
    elif isinstance(prefix, str):
        prefixes = [prefix for _ in encoded_columns]
    elif isinstance(prefix, list):
        if len(prefix) != len(encoded_columns):
            raise ValueError(f"get_dummies received {len(prefix)} prefixes for {len(encoded_columns)} encoded columns")
        prefixes = prefix
    else:
        raise NotImplementedError(f"get_dummies guarantees do not support prefix {prefix!r}")
    return prefixes


def _get_dummies_indicators(
    context: GuaranteeCalculationContext, *, data: nodes.NodeNG, column: Any, prefix: Any, prefix_sep: str
) -> list[_DummiesOutputColumn]:
    """
    pandas creates an indicator for every distinct non-missing value in sorted order, optionally appends a
    missing-value indicator, and optionally drops the first indicator.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    value_counts = _get_value_counts_dict(context, node=data, column=column)
    try:
        values = sorted(value_counts)
    except TypeError as error:
        raise NotImplementedError(f"The values of column {column!r} cannot be sorted") from error
    indicators = [
        _DummiesOutputColumn(name=f"{prefix}{prefix_sep}{value}", source=column, kind="value", value=value) for value in values
    ]
    if kwargs.get_const("dummy_na"):
        indicators.append(_DummiesOutputColumn(name=f"{prefix}{prefix_sep}nan", source=column, kind="missing", value=None))
    if kwargs.get_const("drop_first"):
        indicators = indicators[1:]
    return indicators


def _get_dummies_output_column(
    context: GuaranteeCalculationContext, *, layout: list[_DummiesOutputColumn]
) -> _DummiesOutputColumn:
    matches = [output_column for output_column in layout if output_column.name == context.target_column]
    if len(matches) == 0:
        raise KeyError(f"Column {context.target_column!r} is not part of the get_dummies result")
    output_column = matches[0]
    return output_column


def _get_indicator_count(
    context: GuaranteeCalculationContext, *, data: nodes.NodeNG, output_column: _DummiesOutputColumn, row_count: int
) -> int:
    """Counts the rows in which an indicator column is set."""
    value_counts = _get_value_counts_dict(context, node=data, column=output_column.source)
    if output_column.kind == "missing":
        indicator_count = row_count - sum(value_counts.values())
        return indicator_count
    indicator_count = value_counts[output_column.value]
    return indicator_count


def _calculate_indicator_property(context: GuaranteeCalculationContext, *, indicator_count: int, row_count: int) -> Any:
    """Calculates a property of a binary column with `indicator_count` set values out of `row_count` rows."""
    if row_count == 0:
        raise NotImplementedError("The statistics of an empty indicator column are undefined")
    dtype = _get_dummies_dtype(context)
    match context.property_name:
        case "is_categorical":
            # Indicators are encoded, binary numbers.
            return False
        case "is_numeric":
            # Indicators are encoded, binary numbers.
            return True
        case "hasna":
            # Indicators are set for every row, including rows with a missing source value.
            return False
        case "dtype":
            prop = dtype
        case "min":
            minimum = 0 if indicator_count < row_count else 1
            prop = numpy.dtype(dtype).type(minimum)
        case "max":
            maximum = 1 if indicator_count > 0 else 0
            prop = numpy.dtype(dtype).type(maximum)
        case "nunique":
            prop = 2 if 0 < indicator_count < row_count else 1
        case "mean":
            prop = indicator_count / row_count
        case "variance":
            prop = _indicator_variance(indicator_count, row_count)
        case "std":
            prop = math.sqrt(_indicator_variance(indicator_count, row_count))
        case "l2_norm":
            prop = math.sqrt(indicator_count)
        case _:
            raise NotImplementedError(f"get_dummies does not support property {context.property_name}")
    return prop


def _get_dummies_dtype(context: GuaranteeCalculationContext) -> str:
    dtype = context.state.node_kwarg_resolver.get(context.node).get_const("dtype")
    if dtype is None:
        dtype_name = _DUMMIES_DEFAULT_DTYPE
        return dtype_name
    if not isinstance(dtype, str):
        raise NotImplementedError(f"get_dummies guarantees require a string dtype, received {dtype!r}")
    dtype_name = numpy.dtype(dtype).name
    return dtype_name


def _indicator_variance(indicator_count: int, row_count: int) -> float:
    if row_count < 2:
        # pandas uses `ddof=1`, which leaves the variance of a single value undefined.
        return math.nan
    variance = indicator_count * (row_count - indicator_count) / (row_count * (row_count - 1))
    return variance


def _indicator_correlation(target_count: int, other_count: int, row_count: int, *, is_same_indicator: bool) -> float:
    """Correlation of two mutually exclusive indicators, which is undefined when either one is constant."""
    if target_count in (0, row_count) or other_count in (0, row_count):
        # A constant column has no variance, so its correlation is undefined.
        return math.nan
    if is_same_indicator:
        # A non-constant column is perfectly correlated with itself.
        return 1.0
    correlation = -(target_count * other_count) / math.sqrt(
        target_count * (row_count - target_count) * other_count * (row_count - other_count)
    )
    return correlation


def _get_const_or_sequence(kwargs: EnrichedKwargs, *, keyword: str) -> Any:
    """Resolves a constant argument, or a list or tuple of constants (also when assigned to a variable) as a list."""
    try:
        value = kwargs.get_const(keyword)
    except NotImplementedError:
        value = _get_const_sequence(kwargs, keyword=keyword)
    return value


def _get_const_sequence(kwargs: EnrichedKwargs, *, keyword: str) -> list[Any]:
    sequence = kwargs.get_value(keyword)
    if not isinstance(sequence, nodes.List | nodes.Tuple) or not all(isinstance(ele, nodes.Const) for ele in sequence.elts):
        raise NotImplementedError(f"Argument {keyword!r} is not a constant or a sequence of constants")
    values = [ele.value for ele in sequence.elts]
    return values


def dataframe_drop_columns(context: GuaranteeCalculationContext):
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    ds_name = kwargs.get("self")
    if not isinstance(ds_name, nodes.NodeNG):
        raise TypeError("ds_name is not `nodes.NodeNG`")
    orig_cols = context.state.property_resolver.get_property(node=ds_name, property="columns", prop_type=list[str])
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    dropped_cols = kwargs.get_const("columns")
    if dropped_cols is None:
        return orig_cols
    dropped_cols = set(dropped_cols)
    new_cols = [col for col in orig_cols if col not in dropped_cols]
    return new_cols


def dropna_hasna(context: GuaranteeCalculationContext) -> bool:
    """
    Rows with a missing value in any of the considered columns (`subset`, or all columns) are removed. Columns that
    are not considered only lose their missing values if they had none, or keep them if no rows are removed.
    """
    df_self = _get_validated_dropna_self(context)
    subset = _get_dropna_subset(context, df_self=df_self)
    if context.target_column in subset:
        # Every row with a missing value in this column is removed.
        return False
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    if not hasna:
        # Removing rows cannot introduce missing values.
        return False
    missing_columns = _get_dropna_missing_columns(context, df_self=df_self, subset=subset)
    if len(missing_columns) > 0:
        raise NotImplementedError("dropna removes an unknown subset of the missing values of columns outside its subset")
    # No rows are removed, so the missing values of this column remain.
    return True


def dropna_column_property(context: GuaranteeCalculationContext) -> Any:
    """
    The column structure is unchanged. The statistics of a column are unchanged when no rows are removed, or when
    only that column has missing values: its statistics exclude missing values, and its correlations are calculated
    over pairwise non-missing rows. Otherwise, an unknown subset of the column's values is removed.
    """
    df_self = _get_validated_dropna_self(context)
    subset = _get_dropna_subset(context, df_self=df_self)
    if context.property_name not in _DROPNA_STRUCTURE_PROPERTIES:
        missing_columns = _get_dropna_missing_columns(context, df_self=df_self, subset=subset)
        if len(missing_columns) > 0 and missing_columns != [context.target_column]:
            raise NotImplementedError("dropna removes rows of this column based on missing values in other columns")
    prop = inherit_property(context, data_parameter="self")
    return prop


def dropna_rows(context: GuaranteeCalculationContext) -> Any:
    """
    Calculates the `row_count` or `shape` after removing rows with missing values. This is only derivable when at most
    one considered column has missing values, as the missing values of several columns may share rows.
    """
    df_self = _get_validated_dropna_self(context)
    subset = _get_dropna_subset(context, df_self=df_self)
    missing_columns = _get_dropna_missing_columns(context, df_self=df_self, subset=subset)
    if context.property_name not in ("row_count", "shape"):
        raise NotImplementedError(f"Cannot perform dropna_rows for property {context.property_name}")
    prop = inherit_property(context, data_parameter="self")
    if len(missing_columns) == 0:
        return prop
    if len(missing_columns) > 1:
        raise NotImplementedError("The missing values of several columns may share rows")
    # Exactly the rows in which the only column with missing values has a value are kept.
    value_counts = _get_value_counts_dict(context, node=df_self, column=missing_columns[0])
    row_count = sum(value_counts.values())
    if context.property_name == "row_count":
        return row_count
    shape = (row_count, *prop[1:])
    return shape


def _get_validated_dropna_self(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if kwargs.get_const("axis") not in _DROPNA_AXES:
        raise NotImplementedError("dropna guarantees only support removing rows")
    if not kwargs.is_default_kwarg("thresh"):
        raise NotImplementedError("dropna guarantees do not support thresh")
    if not kwargs.is_default_kwarg("how") and kwargs.get_const("how") != "any":
        raise NotImplementedError("dropna guarantees only support how='any'")
    df_self = kwargs.get("self")
    if not isinstance(df_self, nodes.NodeNG):
        raise TypeError("df_self must be astroid.nodes.NodeNG")
    return df_self


def _get_dropna_subset(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG) -> list[Any]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    subset = _get_const_or_sequence(kwargs, keyword="subset")
    if subset is None:
        subset = list(context.state.property_resolver.get_property(node=df_self, property="columns"))
    elif not isinstance(subset, list):
        subset = [subset]
    return subset


def _get_dropna_missing_columns(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG, subset: list[Any]) -> list[Any]:
    missing_columns = [
        column
        for column in subset
        if context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=column)
    ]
    return missing_columns
