from collections.abc import Collection, Iterable, Sequence

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.base.checker_state import CheckerState
from dille.rules.evaluator import RuleEvaluationContext
from dille.tracing.data_trace import DataTrace

ILLEGAL_STATEFUL_TRANSFORMATIONS = frozenset(
    {
        "sklearn.compose.ColumnTransformer.fit",
        "sklearn.compose.ColumnTransformer.fit_transform",
        "sklearn.decomposition.DictionaryLearning.fit",
        "sklearn.decomposition.DictionaryLearning.fit_transform",
        "sklearn.decomposition.FactorAnalysis.fit",
        "sklearn.decomposition.FactorAnalysis.fit_transform",
        "sklearn.decomposition.FastICA.fit",
        "sklearn.decomposition.FastICA.fit_transform",
        "sklearn.decomposition.IncrementalPCA.fit",
        "sklearn.decomposition.IncrementalPCA.fit_transform",
        "sklearn.decomposition.KernelPCA.fit",
        "sklearn.decomposition.KernelPCA.fit_transform",
        "sklearn.decomposition.LatentDirichletAllocation.fit",
        "sklearn.decomposition.LatentDirichletAllocation.fit_transform",
        "sklearn.decomposition.MiniBatchDictionaryLearning.fit",
        "sklearn.decomposition.MiniBatchDictionaryLearning.fit_transform",
        "sklearn.decomposition.NMF.fit",
        "sklearn.decomposition.NMF.fit_transform",
        "sklearn.decomposition.PCA.fit",
        "sklearn.decomposition.PCA.fit_transform",
        "sklearn.decomposition.SparsePCA.fit",
        "sklearn.decomposition.SparsePCA.fit_transform",
        "sklearn.decomposition.TruncatedSVD.fit",
        "sklearn.decomposition.TruncatedSVD.fit_transform",
        "sklearn.feature_selection.SelectKBest.fit",
        "sklearn.feature_selection.SelectKBest.fit_transform",
        "sklearn.feature_selection.SelectPercentile.fit",
        "sklearn.feature_selection.SelectPercentile.fit_transform",
        "sklearn.feature_selection.VarianceThreshold.fit",
        "sklearn.feature_selection.VarianceThreshold.fit_transform",
        "sklearn.impute.IterativeImputer.fit",
        "sklearn.impute.IterativeImputer.fit_transform",
        "sklearn.impute.KNNImputer.fit",
        "sklearn.impute.KNNImputer.fit_transform",
        "sklearn.impute.SimpleImputer.fit",
        "sklearn.impute.SimpleImputer.fit_transform",
        "sklearn.preprocessing.MaxAbsScaler.fit",
        "sklearn.preprocessing.MaxAbsScaler.fit_transform",
        "sklearn.preprocessing.KBinsDiscretizer.fit",
        "sklearn.preprocessing.KBinsDiscretizer.fit_transform",
        "sklearn.preprocessing.MinMaxScaler.fit",
        "sklearn.preprocessing.MinMaxScaler.fit_transform",
        "sklearn.preprocessing.Normalizer.fit",
        "sklearn.preprocessing.Normalizer.fit_transform",
        "sklearn.preprocessing.OneHotEncoder.fit",
        "sklearn.preprocessing.OneHotEncoder.fit_transform",
        "sklearn.preprocessing.OrdinalEncoder.fit",
        "sklearn.preprocessing.OrdinalEncoder.fit_transform",
        "sklearn.preprocessing.PowerTransformer.fit",
        "sklearn.preprocessing.PowerTransformer.fit_transform",
        "sklearn.preprocessing.QuantileTransformer.fit",
        "sklearn.preprocessing.QuantileTransformer.fit_transform",
        "sklearn.preprocessing.RobustScaler.fit",
        "sklearn.preprocessing.RobustScaler.fit_transform",
        "sklearn.preprocessing.StandardScaler.fit",
        "sklearn.preprocessing.StandardScaler.fit_transform",
        "sklearn.preprocessing.SplineTransformer.fit",
        "sklearn.preprocessing.SplineTransformer.fit_transform",
    }
)


def has_illegal_stateful_transformation_before_splitting(
    context: RuleEvaluationContext,
    *,
    splitting_endpoint: nodes.Call,
    dataset_parameter_name: str,
    illegal_transformations: Collection[str] = ILLEGAL_STATEFUL_TRANSFORMATIONS,
) -> bool:
    """Return whether any dataset in a collection has an illegal transformation."""
    kwargs = context.state.node_kwarg_resolver.get(splitting_endpoint)
    input_data = kwargs.get(dataset_parameter_name)
    if isinstance(input_data, Sequence):
        result = any(
            _has_illegal_transformation(argument, context.state, illegal_transformations, selected_columns=None)
            for argument in input_data
        )
    else:
        result = _has_illegal_transformation(input_data, context.state, illegal_transformations, selected_columns=None)
    return result


def _has_illegal_transformation(
    node: nodes.NodeNG,
    state: CheckerState,
    illegal_transformations: Collection[str],
    selected_columns: set[str] | None,
) -> bool:
    if isinstance(node, AstroidName):
        if not state.data_tracer.trace_exists(node):
            return False
        trace = state.data_tracer.get_trace(node)
        if not isinstance(trace, DataTrace) or trace.get_properties_at(node) is None:
            return False
        resolved = state.data_tracer.resolve_to_assigned_value_node(node)
        if resolved is None or resolved is node:
            return False
        result = _has_illegal_transformation(resolved, state, illegal_transformations, selected_columns)
        return result

    if isinstance(node, nodes.Subscript):
        columns = _selected_columns(node, state)
        if columns is not None:
            if selected_columns is None:
                selected_columns = columns
            else:
                selected_columns = selected_columns.intersection(columns)
        result = _has_illegal_transformation(node.value, state, illegal_transformations, selected_columns)
        return result

    if not isinstance(node, nodes.Call):
        return False

    endpoint = state.call_name_resolver.resolve(node)
    if endpoint in illegal_transformations:
        transformed_input = _get_data_argument(node)
        transformed_columns = _columns_from_input(transformed_input, state)
        if selected_columns is None or transformed_columns is None:
            return True
        return bool(selected_columns.intersection(transformed_columns))

    for data_argument in _get_data_arguments(node):
        if _has_illegal_transformation(data_argument, state, illegal_transformations, selected_columns):
            return True
    return False


def _get_data_arguments(node: nodes.Call) -> Iterable[nodes.NodeNG]:
    # TODO: Currently, we assume that everything is a data argument,
    # while this is clearly not true. Can we have a mapping of
    # function definitions to data parameters at some point?
    return node.args


def _get_data_argument(node: nodes.Call) -> nodes.NodeNG | None:
    # TODO: See comment `_get_data_arguments`; that applies here too,
    # as picking the first element is a pretty strong assumption about
    # the data parameter.
    return node.args[0] if node.args else None


def _columns_from_input(node: nodes.NodeNG | None, state: CheckerState) -> set[str] | None:
    if isinstance(node, nodes.Subscript):
        return _selected_columns(node, state)
    return None


def _selected_columns(node: nodes.Subscript, state: CheckerState) -> set[str] | None:
    slice_node = node.slice
    if isinstance(slice_node, AstroidName):
        if not state.data_tracer.trace_exists(slice_node):
            return None
        resolved = state.data_tracer.resolve_to_assigned_value_node(slice_node)
        if resolved is None:
            return None
        slice_node = resolved
    if isinstance(slice_node, nodes.List):
        columns = {
            element.value for element in slice_node.elts if isinstance(element, nodes.Const) and isinstance(element.value, str)
        }
        return columns if len(columns) == len(slice_node.elts) else None
    if isinstance(slice_node, nodes.Const) and isinstance(slice_node.value, str):
        return {slice_node.value}
    return None
