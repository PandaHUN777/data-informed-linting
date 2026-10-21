"""Reusable checks for validation data usage."""

from collections.abc import Collection

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.astroid_tools.types import AstroidName
from dille.exceptions.dille_exception import DilleException
from dille.rules.evaluator import RuleEvaluationContext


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

    fit_kwargs = build_enriched_kwargs_from_call(fit_call, context.state, set_defaults=False)
    training_data = fit_kwargs.get_node(training_data_parameter)
    validation_data = context.kwargs.get_node(validation_data_parameter)

    training_signature = _dataset_signature(training_data, context)
    validation_signature = _dataset_signature(validation_data, context)
    uses_distinct_data = training_signature != validation_signature
    return uses_distinct_data


def _dataset_signature(node: nodes.NodeNG, context: RuleEvaluationContext) -> tuple[object, ...]:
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
        signature = _dataset_signature(assignment.value, context)
        if isinstance(assignment_target, nodes.Tuple):
            signature = ("tuple_item", signature, tuple_index)
        return signature

    if isinstance(node, nodes.Call):
        arguments = tuple(_dataset_signature(argument, context) for argument in node.args)
        keyword_arguments = tuple((keyword.arg, _dataset_signature(keyword.value, context)) for keyword in node.keywords)
        if len(arguments) == 1 and len(keyword_arguments) == 0:
            signature = arguments[0]
            return signature
        signature = ("call", arguments, keyword_arguments)
        return signature

    if isinstance(node, nodes.Subscript):
        signature = ("subscript", _dataset_signature(node.value, context), node.slice.as_string())
        return signature

    signature = (type(node).__name__, node.as_string())
    return signature
