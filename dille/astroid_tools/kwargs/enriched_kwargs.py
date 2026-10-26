import logging
from typing import Any, overload

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.function_interface import get_function_interface
from dille.astroid_tools.kwargs.kwargs import Kwarg, Kwargs, _is_astroid_kwarg_entry, build_kwargs_from_call
from dille.astroid_tools.types import AstroidName
from dille.base.checker_state import CheckerState
from dille.tracing.data_tracer import DataTracer
from dille.util.depricated import dille_deprecated
from dille.util.importing.dynamic_imports import import_method

logger = logging.getLogger(__name__)


class EnrichedKwargs(Kwargs):
    """
    Wrapper class for `Kwargs` that enriches its functionality by using
    Dille data tracing to resolve constants and names.
    """

    def __init__(self, kwargs: dict[str, Kwarg], data_tracer: DataTracer):
        super().__init__(kwargs)
        self._data_tracer = data_tracer

    @classmethod
    def from_kwargs(cls, kwargs: Kwargs, data_tracer: DataTracer) -> "EnrichedKwargs":
        inst = cls(kwargs._kwargs, data_tracer)
        return inst

    def get(self, keyword: str) -> Any:
        argument = super().get(keyword)
        if isinstance(argument, AstroidName):
            argument = self._data_tracer.resolve_to_canonical_name_node(argument)
        return argument

    def get_node(self, keyword: str) -> nodes.NodeNG:
        """Return an astroid argument without resolving names through the data tracer."""
        argument = super().get(keyword)
        if not isinstance(argument, nodes.NodeNG):
            raise TypeError(f"Expected a single astroid node for {keyword}, received {type(argument)}")
        return argument

    def get_const(self, keyword: str) -> Any:
        argument = self._get_value(keyword)
        if isinstance(argument, nodes.Const):
            return argument.value
        elif isinstance(argument, AstroidName):
            argument = self._get_const_through_name_resolve(argument)
            return argument
        elif _is_astroid_kwarg_entry(argument):
            raise NotImplementedError(f"No support for resolving astroid objects other than Name; received: {type(argument)}")
        else:
            return argument

    def _get_const_through_name_resolve(self, node: AstroidName) -> str:
        resolved_name = self._data_tracer.resolve_to_assigned_value_node(node)
        if not isinstance(resolved_name, nodes.Const):
            raise NotImplementedError("Extracting constant from type", resolved_name)
        const = resolved_name.value
        return const


@dille_deprecated("use `build_enriched_kwargs`")
def build_enriched_kwargs_from_call(node: nodes.Call, state: CheckerState, set_defaults: bool = True) -> EnrichedKwargs:
    # TODO: Replace all calls to this with `build_enriched_kwargs`
    return build_enriched_kwargs(node, state, set_defaults)


@dille_deprecated("use `build_enriched_kwargs`")
def build_enriched_kwargs_from_subscript(node: nodes.Subscript, state: CheckerState) -> EnrichedKwargs:
    # TODO: Replace all calls to this with `build_enriched_kwargs`
    return build_enriched_kwargs(node, state)


@overload
def build_enriched_kwargs(node: nodes.Call, state: CheckerState, set_defaults: bool = True) -> EnrichedKwargs: ...


@overload
def build_enriched_kwargs(node: nodes.Subscript, state: CheckerState, set_defaults: bool = True) -> EnrichedKwargs: ...


def build_enriched_kwargs(node: nodes.Call | nodes.Subscript, state: CheckerState, set_defaults: bool = True) -> EnrichedKwargs:
    if isinstance(node, nodes.Call):
        return _build_enriched_kwargs_from_call(node, state, set_defaults)
    elif isinstance(node, nodes.Subscript):
        return _build_enriched_kwargs_from_subscript(node, state)
    else:
        raise TypeError("Expected nodes.Call | nodes.Subscript, recieved", type(node))


def _build_enriched_kwargs_from_call(node: nodes.Call, state: CheckerState, set_defaults: bool = True) -> EnrichedKwargs:
    """Factory method to create `EnrichedKwargs` intead of `Kwargs` objects."""
    # TODO: The way this method is currently called (ad hoc) stimulates the antipattern that
    # we distribute the CheckerState everywhere. We should rethink this. Probably by wrapping
    # call objects or something where we (automatically) create enriched kwargs. This should
    # probably be merged with CallNameResolver as well, as that thing causes the same antipattern.

    # TODO: We can't utilize caching here right now, so it's disabled, but it would be better if we did.
    func_id = state.call_name_resolver.resolve(node)
    if func_id is None:
        raise RuntimeError("Could not find function ID")
    func = import_method(func_id)
    func_interface = get_function_interface(func)
    kwargs = build_kwargs_from_call(node, func_interface, set_defaults)
    kwargs = EnrichedKwargs(kwargs=kwargs._kwargs, data_tracer=state.data_tracer)
    return kwargs


def _build_enriched_kwargs_from_subscript(node: nodes.Subscript, state: CheckerState) -> EnrichedKwargs:
    """Factory method to create `EnrichedKwargs` intead of `Kwargs` objects."""
    kwargs = {"self": Kwarg(node.value), "slice": Kwarg(node.slice)}
    enriched_kwargs = EnrichedKwargs(kwargs=kwargs, data_tracer=state.data_tracer)
    return enriched_kwargs
