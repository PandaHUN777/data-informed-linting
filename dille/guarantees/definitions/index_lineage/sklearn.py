"""
Guarantees of the `index_lineage` and `index_name` of scikit-learn functions and estimators. Splitting and shuffling
keep the labels of pandas inputs; transformers return arrays without labels, unless `set_output(transform="pandas")`
makes them return a DataFrame with the labels of the input.
"""

from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_LINEAGE,
    INDEX_NAME,
    INDEX_PROPERTIES,
    NoLabels,
    Unknown,
    fresh_index_property,
    inherit_index_property,
    resolve_index_lineage,
    subset_index_property,
)
from dille.guarantees.calculators.sklearn_util import DEFAULT_OUTPUT_CONTAINER, get_transformer_output_container
from dille.guarantees.decorators import guarantee, multi_guarantee
from dille.guarantees.definitions.sklearn.utils.util import get_sampled_input
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

_PANDAS_OUTPUT_CONTAINER = "pandas"
_PREPROCESSING = "sklearn.preprocessing"
# Transformers whose `transform` and `fit_transform` return the container that `set_output` configures.
_CONFIGURABLE_TRANSFORMER_ENDPOINTS = (
    "sklearn.decomposition.IncrementalPCA.fit_transform",
    "sklearn.decomposition.PCA.fit_transform",
    "sklearn.decomposition.PCA.transform",
    "sklearn.decomposition.TruncatedSVD.fit_transform",
    "sklearn.feature_extraction.DictVectorizer.fit_transform",
    "sklearn.feature_selection.RFE.fit_transform",
    "sklearn.feature_selection.RFE.transform",
    "sklearn.feature_selection.SelectFromModel.transform",
    "sklearn.feature_selection.SelectKBest.fit_transform",
    "sklearn.feature_selection.SelectKBest.transform",
    "sklearn.impute.IterativeImputer.fit_transform",
    "sklearn.impute.IterativeImputer.transform",
    "sklearn.impute.KNNImputer.fit_transform",
    "sklearn.impute.KNNImputer.transform",
    "sklearn.impute.SimpleImputer.fit_transform",
    "sklearn.impute.SimpleImputer.transform",
    "sklearn.manifold.TSNE.fit_transform",
    f"{_PREPROCESSING}.MaxAbsScaler.fit_transform",
    f"{_PREPROCESSING}.MaxAbsScaler.transform",
    f"{_PREPROCESSING}.MinMaxScaler.fit_transform",
    f"{_PREPROCESSING}.MinMaxScaler.transform",
    f"{_PREPROCESSING}.Normalizer.fit_transform",
    f"{_PREPROCESSING}.Normalizer.transform",
    f"{_PREPROCESSING}.OneHotEncoder.fit_transform",
    f"{_PREPROCESSING}.OneHotEncoder.transform",
    f"{_PREPROCESSING}.OrdinalEncoder.fit_transform",
    f"{_PREPROCESSING}.OrdinalEncoder.transform",
    f"{_PREPROCESSING}.PolynomialFeatures.fit_transform",
    f"{_PREPROCESSING}.PowerTransformer.fit_transform",
    f"{_PREPROCESSING}.PowerTransformer.transform",
    f"{_PREPROCESSING}.QuantileTransformer.fit_transform",
    f"{_PREPROCESSING}.RobustScaler.fit_transform",
    f"{_PREPROCESSING}.RobustScaler.transform",
    f"{_PREPROCESSING}.StandardScaler.fit_transform",
    f"{_PREPROCESSING}.StandardScaler.transform",
)
# Functions and methods that always return arrays or sparse matrices: `set_output` does not apply to them (e.g., to
# `inverse_transform`, label encoders, or predictions), or they return sparse matrices, which it cannot wrap.
_ARRAY_ENDPOINTS = (
    "sklearn.cluster.KMeans.fit_predict",
    "sklearn.feature_extraction.text.CountVectorizer.fit_transform",
    "sklearn.feature_extraction.text.CountVectorizer.transform",
    "sklearn.feature_extraction.text.TfidfTransformer.fit_transform",
    "sklearn.feature_extraction.text.TfidfVectorizer.fit_transform",
    "sklearn.feature_extraction.text.TfidfVectorizer.transform",
    "sklearn.linear_model.LogisticRegression.predict_proba",
    f"{_PREPROCESSING}.LabelBinarizer.fit_transform",
    f"{_PREPROCESSING}.LabelEncoder.fit_transform",
    f"{_PREPROCESSING}.LabelEncoder.inverse_transform",
    f"{_PREPROCESSING}.LabelEncoder.transform",
    f"{_PREPROCESSING}.MinMaxScaler.inverse_transform",
    f"{_PREPROCESSING}.StandardScaler.inverse_transform",
    f"{_PREPROCESSING}.label_binarize",
    f"{_PREPROCESSING}.minmax_scale",
    f"{_PREPROCESSING}.normalize",
    f"{_PREPROCESSING}.scale",
)


@guarantee(
    guarantee_id="IL-0022",
    api_endpoint="sklearn.model_selection.train_test_split",
    applies_to=INDEX_PROPERTIES,
)
def train_test_split_index(context: GuaranteeCalculationContext) -> Any:
    """
    Every split of an input is a subset of its rows, with their labels (or an array, for an array input). The train and
    test splits are different subsets, so they are not equal (see `SubsetOf`).
    """
    if context.output_idx is None or context.output_idx < 0:
        raise ValueError("A non-negative output_idx is required for a train_test_split result")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get(keyword="arrays")[context.output_idx // 2]
    index_property = subset_index_property(context, data=data)
    return index_property


@guarantee(
    guarantee_id="IL-0023",
    api_endpoint="sklearn.utils.shuffle",
    applies_to=INDEX_PROPERTIES,
)
def shuffle_index(context: GuaranteeCalculationContext) -> Any:
    """Shuffling permutes the rows of every input, which keeps their labels (without `n_samples`)."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = get_sampled_input(context)
    if kwargs.get_const(keyword="n_samples") is not None:
        index_property = subset_index_property(context, data=data)
        return index_property
    index_property = inherit_index_property(context, data=data)
    return index_property


@guarantee(
    guarantee_id="IL-0024",
    api_endpoint="sklearn.utils.resample",
    applies_to=INDEX_PROPERTIES,
)
def resample_index(context: GuaranteeCalculationContext) -> Any:
    """
    Sampling without replacement keeps a subset of the rows with their labels; sampling with replacement (the default)
    can repeat them, which makes the labels unknown. `index_lineage` is structural, so the sampling design decision does
    not apply to it.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = get_sampled_input(context)
    replaces = kwargs.get_const(keyword="replace")
    if replaces is False:
        index_property = subset_index_property(context, data=data)
        return index_property
    if context.property_name == INDEX_NAME:
        index_property = inherit_index_property(context, data=data)
        return index_property
    lineage = Unknown()
    return lineage


@multi_guarantee(
    guarantee_id="IL-0025",
    api_endpoints=_CONFIGURABLE_TRANSFORMER_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def transformer_index(context: GuaranteeCalculationContext) -> Any:
    """
    A transformer returns an array without labels by default. With `set_output(transform="pandas")`, it returns a
    DataFrame with the labels of a DataFrame input, or with a new default index for an array input. Other containers,
    and a global configuration that is not overridden, are not resolved.
    """
    container = get_transformer_output_container(context)
    if container == DEFAULT_OUTPUT_CONTAINER and context.property_name == INDEX_LINEAGE:
        lineage = NoLabels()
        return lineage
    if container == DEFAULT_OUTPUT_CONTAINER:
        raise ValueError("An array has no index")
    if container != _PANDAS_OUTPUT_CONTAINER and context.property_name == INDEX_LINEAGE:
        # The container (e.g., a global configuration) is not resolved, so neither are its labels.
        lineage = Unknown()
        return lineage
    if container != _PANDAS_OUTPUT_CONTAINER:
        raise GuaranteeNotImplementedError(f"The index of the {container or 'globally configured'} output is not resolved")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get(keyword="X", obj_type=nodes.NodeNG)
    input_lineage = resolve_index_lineage(context, node=data)
    if isinstance(input_lineage, NoLabels):
        index_property = fresh_index_property(context)
        return index_property
    index_property = inherit_index_property(context, data=data)
    return index_property


@multi_guarantee(
    guarantee_id="IL-0026",
    api_endpoints=_ARRAY_ENDPOINTS,
    applies_to=(INDEX_LINEAGE,),
)
def array_output_index(context: GuaranteeCalculationContext) -> NoLabels:
    """These functions and methods return arrays (or sparse matrices), whose rows have no labels."""
    lineage = NoLabels()
    return lineage
