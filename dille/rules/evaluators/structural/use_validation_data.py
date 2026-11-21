"""Reusable checks for validation data usage."""

from collections.abc import Collection
from typing import TypeAlias

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.exceptions.dille_exception import DilleException
from dille.rules.evaluator import RuleEvaluationContext

DatasetSignatureCache: TypeAlias = dict[nodes.NodeNG, tuple[object, ...]]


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


def _dataset_signature(
    node: nodes.NodeNG, context: RuleEvaluationContext, cache: DatasetSignatureCache
) -> tuple[object, ...]:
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
        arguments = tuple(_dataset_signature(argument, context, cache) for argument in node.args)
        keyword_arguments = tuple(
            (keyword.arg, _dataset_signature(keyword.value, context, cache)) for keyword in node.keywords
        )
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
