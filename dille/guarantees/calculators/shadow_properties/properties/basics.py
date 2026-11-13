from typing import Any

from pandas import DataFrame, Series

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import shadow_property

# TODO: we should verify that these objects return basic python
# objects instead of, e.g., pandas objects.


@shadow_property(input_type="either")
def columns(dataset: DataFrame, context: GuaranteeCalculationContext):
    if context.target_column is not None:
        cols = [context.target_column]
    else:
        # Please don't make this a `PandasObjectProxy`, it will mess up
        # the internals of `dille` as that assumes we can just use it
        # as an iterator.
        cols = list(dataset.columns)
    return cols


@shadow_property(input_type="either")
def shape(dataset: DataFrame, series: Series | None = None):
    if series is None:
        return dataset.shape
    else:
        return series.shape


@shadow_property(input_type="either")
def row_count(dataset: DataFrame):
    # TODO: If we are using sampling, this is based on the sample,
    # which is always lower than the actual amount.
    return dataset.shape[0]


@shadow_property(input_type="either")
def column_count(dataset: DataFrame):
    return dataset.shape[1]


@shadow_property()
def dtype(series: Series):
    return series.dtype.name


@shadow_property()
def nunique(series: Series):
    return series.nunique()


@shadow_property()
def unique(series: Series):
    # A list keeps the values accessible; a numpy array would be wrapped in an `ObjectProxy` that drops its elements.
    prop = series.unique().tolist()
    return prop


@shadow_property()
def hasna(series: Series):
    return series.hasnans


@shadow_property()
def value_counts(series: Series) -> dict[Any, int]:
    # A dict of native Python values, ordered by descending count as `Series.value_counts` is.
    counts = series.value_counts()
    prop = dict(zip(counts.index.tolist(), counts.tolist()))
    return prop


@shadow_property(is_numerical=True)
def mean(series: Series):
    return series.mean()


@shadow_property(is_numerical=True)
def median(series: Series):
    return series.median()


@shadow_property(is_numerical=True)
def q25(series: Series):
    return series.quantile(0.25)


@shadow_property(is_numerical=True)
def q75(series: Series):
    return series.quantile(0.75)


@shadow_property(is_numerical=True)
def std(series: Series):
    return series.std()


@shadow_property(is_numerical=True)
def variance(series: Series):
    return series.var()


@shadow_property(is_numerical=True)
def sum(series: Series):
    return series.sum()


@shadow_property(is_numerical=True)
def min(series: Series):
    return series.min()


@shadow_property(is_numerical=True)
def max(series: Series):
    return series.max()


@shadow_property()
def is_numeric(series: Series):
    # TODO: Apparently a bunch of deprecated guarantees and rules
    # reference this, but it does not have an implementation...
    raise NotImplementedError('is_categorical')


@shadow_property()
def is_categorical(series: Series):
    # TODO: Apparently a bunch of deprecated guarantees and rules
    # reference this, but it does not have an implementation...
    raise NotImplementedError('is_categorical')
