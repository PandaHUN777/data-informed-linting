import numpy
from pandas import DataFrame, Series
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

from dille.guarantees.calculators.shadow_properties.annotations import COLUMN_STATISTIC_TAG, CORRELATION_TAG, shadow_property
from dille.guarantees.calculators.shadow_properties.helper import preprocess_for_numerical_operation


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def skew(series: Series):
    return stats.skew(series)


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def l2_norm(series: Series):
    return numpy.linalg.norm(series)


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def shapiro(series: Series):
    return stats.shapiro(series)


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def anderson(series: Series):
    # `AndersonResult` holds a `FitParams` object which cannot be pickled, which breaks
    # writing precomputed files. Only keep the (picklable) values that the rules consume.
    result = stats.anderson(series)
    prop = (result.statistic, result.critical_values, result.significance_level)
    return prop


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def normaltest(series: Series):
    return stats.normaltest(series)


@shadow_property(is_numerical=True, tags=(CORRELATION_TAG,))
def pearson(series: Series, dataset: DataFrame):
    """Maps every column to its Pearson correlation with the column; see `spearman` for coefficients that are NaN."""
    prop = dict()
    for col in dataset.columns:
        other_data = preprocess_for_numerical_operation(dataset[col])
        prop[col] = series.corr(other_data, method="pearson")
    return prop


@shadow_property(is_numerical=True, tags=(CORRELATION_TAG,))
def spearman(series: Series, dataset: DataFrame):
    """
    Maps every column to its Spearman correlation with the column. A coefficient is NaN when it is undefined: pandas
    reports NaN when either column is constant. Guarantees can change coefficients to NaN as well, for columns that an
    operation adds without variance (e.g., the all-NaN columns of `DataFrame.align`, see `fill_undefined_correlations`).
    Consumers (e.g., rules) must treat NaN as undefined, rather than as evidence of a weak or a strong correlation.
    """
    prop = dict()
    for col in dataset.columns:
        other_data = preprocess_for_numerical_operation(dataset[col])
        prop[col] = series.corr(other_data, method="spearman")
    return prop


@shadow_property(is_numerical=True, tags=(CORRELATION_TAG,))
def kendall(series: Series, dataset: DataFrame):
    """Maps every column to its Kendall correlation with the column; see `spearman` for coefficients that are NaN."""
    prop = dict()
    for col in dataset.columns:
        other_data = preprocess_for_numerical_operation(dataset[col])
        prop[col] = series.corr(other_data, method="kendall")
    return prop


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def max_z_score(series: Series):
    mn = series.mean()
    _std = series.std()
    if _std == 0:
        max_z = 0
    else:
        z_scores = (series - mn) / _std
        max_z = z_scores.abs().max()
    return max_z


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def kurtosis(series: Series):
    kurt = stats.kurtosis(series)
    return kurt


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def max_mad_score(series: Series):
    """Median Absolute Deviation (MAD)"""
    median = series.median()
    median_error = (series - median).abs()
    mad = median_error.median()
    mad_scores = median_error / mad
    max_mad = mad_scores.max()
    return max_mad


@shadow_property(input_type="either", is_numerical=True)
def vif(series: Series, dataset: DataFrame):
    # TODO: How is this supposed to work?
    X = dataset.copy()
    X_with_const = add_constant(X)
    vif_data = DataFrame()
    vif_data["feature"] = X_with_const.columns
    vif_data["VIF"] = [variance_inflation_factor(X_with_const.values, i) for i in range(X_with_const.shape[1])]
    vif_data = vif_data[vif_data["feature"] != "const"]
    return vif_data
