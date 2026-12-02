"""Reusable checks for validation data usage."""

import inspect
from collections.abc import Collection
from typing import TypeAlias

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.exceptions.dille_exception import DilleException
from dille.rules.evaluator import RuleEvaluationContext
from dille.util.importing.dynamic_imports import import_object

DatasetSignatureCache: TypeAlias = dict[nodes.NodeNG, tuple[object, ...]]

# Following scikit-learn's duck typing, a class that implements this method is an estimator.
_ESTIMATOR_METHOD = "fit"


def uses_distinct_validation_data(
    context: RuleEvaluationContext,
    *,
    fit_endpoints: Collection[str],
    training_data_parameter: str,
    validation_data_parameter: str,
) -> bool:
    """Check whether a fitted predictor is evaluated on data distinct from its training data."""
    fit_call = context.state.call_tracer.get_last_call_of_type(context.call_node, fit_endpoints)
    if fit_call is None:
        raise DilleException(f"Could not find a previous fit call for {fit_endpoints}.")

    fit_kwargs = context.state.node_kwarg_resolver.get(fit_call, set_defaults=False)
    training_data = fit_kwargs.get_node(keyword=training_data_parameter)
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    validation_data = kwargs.get_node(keyword=validation_data_parameter)

    # Shared between both signatures so that common ancestors yield the very same sub-signature objects;
    # tuple comparison skips identical elements, which keeps the comparison below linear.
    signature_cache: DatasetSignatureCache = dict()
    training_signature = _dataset_signature(training_data, context, signature_cache)
    validation_signature = _dataset_signature(validation_data, context, signature_cache)
    uses_distinct_data = training_signature != validation_signature
    return uses_distinct_data


def _dataset_signature(node: nodes.NodeNG, context: RuleEvaluationContext, cache: DatasetSignatureCache) -> tuple[object, ...]:
    """
    Memoized entry point of `_compute_dataset_signature`. Datasets commonly reach the same
    ancestor through multiple arguments (e.g., `pd.merge(df, df)`), so walking them without
    a cache is exponential in the number of such steps.
    """
    if node in cache:
        cached_signature = cache[node]
        return cached_signature
    signature = _compute_dataset_signature(node, context, cache)
    cache[node] = signature
    return signature


def _compute_dataset_signature(
    node: nodes.NodeNG, context: RuleEvaluationContext, cache: DatasetSignatureCache
) -> tuple[object, ...]:
    if isinstance(node, AstroidName):
        data_tracer = context.state.data_tracer
        if not data_tracer.trace_exists(node):
            signature = ("name", node.name)
            return signature

        trace = data_tracer.get_singular_trace(node)
        assigned_name = trace.get_properties_at(node)
        if not isinstance(assigned_name, nodes.AssignName):
            raise DilleException(f"Could not find an assignment for dataset {node.name}.")
        assignment_target = assigned_name.parent
        if isinstance(assignment_target, nodes.Tuple):
            tuple_index = assignment_target.elts.index(assigned_name)
            assignment = assignment_target.parent
        else:
            assignment = assignment_target
        if not isinstance(assignment, nodes.Assign | nodes.AnnAssign) or assignment.value is None:
            raise DilleException(f"Could not find an assigned value for dataset {node.name}.")
        signature = _dataset_signature(assignment.value, context, cache)
        if isinstance(assignment_target, nodes.Tuple):
            signature = ("tuple_item", signature, tuple_index)
        return signature

    if isinstance(node, nodes.Call):
        positional_arguments = list()
        receiver = _get_data_receiver(node, context)
        if receiver is not None:
            # The data that a method is called on (e.g., `df` in `df.drop(columns=...)`) is its implicit first argument;
            # without it, the same method called on distinct datasets would yield the same signature.
            receiver_signature = _dataset_signature(receiver, context, cache)
            positional_arguments.append(receiver_signature)
        positional_arguments.extend(_dataset_signature(argument, context, cache) for argument in node.args)
        arguments = tuple(positional_arguments)
        keyword_arguments = tuple((keyword.arg, _dataset_signature(keyword.value, context, cache)) for keyword in node.keywords)
        if len(arguments) == 1 and len(keyword_arguments) == 0:
            signature = arguments[0]
            return signature
        signature = ("call", arguments, keyword_arguments)
        return signature

    if isinstance(node, nodes.Subscript):
        value_signature = _dataset_signature(node.value, context, cache)
        slice_string = node.slice.as_string()
        signature = ("subscript", value_signature, slice_string)
        return signature

    signature = (type(node).__name__, node.as_string())
    return signature


def _get_data_receiver(call: nodes.Call, context: RuleEvaluationContext) -> nodes.NodeNG | None:
    """
    Returns the data that `call` is a method of (e.g., `df` in `df.drop(columns=...)`), or `None` when `call` is not
    called on data. That is the case for functions (e.g., `pandas.read_csv(...)`) and for methods of estimators (e.g.,
    `scaler.transform(X)`), which both process the data in their arguments instead.
    """
    if not isinstance(call.func, nodes.Attribute):
        return None  # A function that is called by its bare name (e.g., `len(X)`) has no receiver.
    receiver = call.func.expr
    receiver_root = receiver
    while isinstance(receiver_root, nodes.Attribute | nodes.Subscript):
        # The object of an attribute or a subscript (e.g., `df` in `df.values.reshape(...)`) is the data.
        receiver_root = receiver_root.value if isinstance(receiver_root, nodes.Subscript) else receiver_root.expr
    if not isinstance(receiver_root, AstroidName) or not context.state.data_tracer.trace_exists(receiver_root):
        # Modules (e.g., `pandas` in `pandas.read_csv(...)`) are imported rather than assigned, so they aren't traced.
        return None
    if _is_estimator_method(call, context):
        # The result of an estimator's method (e.g., `scaler.fit_transform(X)`) must keep the signature of its argument,
        # so that fitting on transformed training data and evaluating on the untransformed data is still reported.
        return None
    return receiver


def _is_estimator_method(call: nodes.Call, context: RuleEvaluationContext) -> bool:
    endpoint = context.state.call_name_resolver.resolve(call)
    if endpoint is None:
        # The name resolver fails on some data receivers (e.g., ones unpacked from `train_test_split`), whereas estimators
        # are typically constructed directly, so an unresolved receiver is assumed to be data.
        return False
    owner_name, _, _ = endpoint.rpartition(".")
    try:
        owner = import_object(owner_name)
    except ImportError:
        # The resolved owner can't always be imported (e.g., when its library isn't installed); without its class, the
        # receiver can't be shown to be an estimator.
        return False
    is_estimator = inspect.isclass(owner) and hasattr(owner, _ESTIMATOR_METHOD)
    return is_estimator
