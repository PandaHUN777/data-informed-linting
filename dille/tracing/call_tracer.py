import logging
from collections.abc import Collection, Generator, Sequence
from typing import Optional, Tuple, TypeAlias

import astroid
import astroid.nodes as nodes

from dille.astroid_tools.astroid_command_helper import AstroidCommandHelper
from dille.astroid_tools.astroid_exception import DilleAstroidNodeException
from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.node_timestamp import get_timestamp_from
from dille.astroid_tools.node_to_string import node_to_string
from dille.base.checker_state import CheckerState
from dille.exceptions.decorator import raise_as
from dille.exceptions.dille_exception import DilleException
from dille.tracing.data_tracer import DataTrace, format_as_subscript
from dille.util.dicts.safe_dict import SafeDict

logger = logging.getLogger(__name__)

NameType: TypeAlias = nodes.Subscript | nodes.Name | nodes.AssignName | nodes.AssignAttr | nodes.Attribute


class CallTracerException(DilleAstroidNodeException):
    """Error that's raised when the CallTracer fails."""


class NoSuchCallException(DilleException):
    """Error that's raised when the requested call does not exist."""


# TODO: This exception is almost useless as it's immediately
# encapsulated in a CallTracerException. We can probably remove this.


class CallTracer(AstroidCommandHelper[None]):
    def __init__(self, state: CheckerState):
        self._state = state
        self._call_trace = SafeDict[tuple, list](default_value=list)
        super().__init__(command_prefix="_add_trace_for_")

    @raise_as(CallTracerException)
    def add_trace(self, node: nodes.NodeNG):
        trace = self.invoke_command(node)
        return trace

    def _add_trace_for_call(self, call_node: nodes.Call):
        obj_name = _get_name_from_call(call_node)
        key = (*obj_name[:-1],)
        self._call_trace[key].append(call_node)

    def _add_trace_for_assign(self, assign_node: nodes.Assign):
        call_node = assign_node.value
        if not isinstance(call_node, nodes.Call):
            return
        for target in assign_node.targets:
            if isinstance(target, nodes.Tuple):
                real_targets = target.elts
            else:
                real_targets = [target]

            for targ in real_targets:
                if not isinstance(targ, NameType):
                    raise TypeError(f"Expected NameType for targ, received {type(targ)}")
                key = _resolve_named_object(targ)
                self._call_trace[key].append(call_node)

    def _add_trace_for_annassign(self, ann_assign_node: nodes.AnnAssign):
        call_node = ann_assign_node.value
        if not isinstance(call_node, nodes.Call):
            return
        target = ann_assign_node.target
        if isinstance(target, nodes.Tuple):
            real_targets = target.elts
        else:
            real_targets = [target]
        for targ in real_targets:
            if not isinstance(targ, NameType):
                raise TypeError(f"Expected NameType for targ, received {type(targ)}")
            key = _resolve_named_object(targ)
            self._call_trace[key].append(call_node)

    @raise_as(CallTracerException)
    def get_trace(self, call_node: nodes.Call) -> Sequence[nodes.NodeNG]:
        obj_name = _get_name_from_call(call_node)
        key = (*obj_name[:-1],)
        trace = self._call_trace[key]
        return trace

    @raise_as(CallTracerException)
    def get_constructor_of(self, node: nodes.Call, constructor_name: Optional[str] = None) -> Optional[nodes.NodeNG]:
        is_constructor = _is_constructor(node, constructor_name)
        if is_constructor is True:
            return node

        # We resolve the name to its last assignment,
        # and test if that's the constructor.
        if not isinstance(node.func, nodes.Name | nodes.Attribute):
            raise TypeError(f"Expected nodes.Name | nodes.Attribute for node.func, received {type(node.func)}")
        current = node.func
        while isinstance(current, nodes.Attribute):
            current = current.expr
        if not isinstance(current, nodes.Name):
            raise NotImplementedError(f"Identifying constructor with type {type(current)}.")
        trace = self._state.data_tracer.get_trace(current)
        if not isinstance(trace, DataTrace):
            raise TypeError(f"Expected DataTrace for trace, received {type(trace)}")
        constr_call = self._state.data_tracer.resolve_to_assigned_value_node(current)
        if constr_call is None:
            raise TypeError("constr_call cannot be None.")
        if not isinstance(constr_call, nodes.Call):
            raise TypeError(f"Expected nodes.Call for constr_call, received {type(constr_call)}")
        is_constructor = _is_constructor(constr_call, constructor_name)
        if is_constructor is None or not is_constructor:
            raise NoSuchCallException(f"Constructor for {node_to_string(node)}, where {constructor_name=}.")
        return constr_call

    @raise_as(CallTracerException)
    def get_constructor_kwargs_of_unsafe(self, call_node: nodes.Call) -> EnrichedKwargs:
        """
        Wrapper for `get_constructor_kwargs_of` that raises an error when the built kwargs is `None`

        :param call_node: The call node for which the kwargs are calculated.
        :type call_node: nodes.Call
        :return: The kwargs of the specified call node.
        :rtype: EnrichedKwargs
        """
        kwargs = self.get_constructor_kwargs_of(call_node)
        if kwargs is None:
            raise DilleException(f"Could not find kwargs for call node {call_node}")
        return kwargs

    @raise_as(CallTracerException)
    def get_constructor_kwargs_of(self, call_node: nodes.Call) -> Optional[EnrichedKwargs]:
        """
        Helper method that calls `get_constructor_of`
        and immediately extracts its kwargs.
        """
        constructor = self.get_constructor_of(call_node)
        if constructor is None:
            return None
        if not isinstance(constructor, nodes.Call):
            raise TypeError(f"Expected nodes.Call for constructor, received {type(constructor)}")
        kwargs = self._state.node_kwarg_resolver.get(constructor)
        return kwargs

    @raise_as(CallTracerException)
    def get_last_call_of_type(
        self, call_node: nodes.Call, method_name: str | Collection[str], *, inclusive: bool = False
    ) -> nodes.Call | None:
        """
        Returns the last call to any of the specified methods. If no such
        call exists, it raises an exception. This method generally assumeds
        fully specified names (i.e., including package names, etc.), for
        example, `sklearn.preprocessing.StandardScaler.fit`, but also allows
        wildcards, for example `*.fit`, which will capture anything ending
        with fit.
        """
        # TODO: This fails when the value is renamed at some point; e.g., `a = Constr(); b = a`
        # where we try to find the constructor of `b`.
        if isinstance(method_name, str):
            all_method_names = set((method_name,))
        else:
            all_method_names = set(method_name)
        full_method_names = {name for name in all_method_names if not name.startswith("*")}
        partial_method_names = {name[1:] for name in all_method_names if name not in full_method_names}
        trace = self.get_trace(call_node)
        final_t = get_timestamp_from(call_node)
        last_constr = None
        for ele in trace:
            ele_t = get_timestamp_from(ele)
            if (not inclusive and ele_t >= final_t) or (inclusive and ele_t > final_t):
                break
            if not isinstance(ele, nodes.Call):
                continue
            func_name = self._state.call_name_resolver.resolve(ele)
            if func_name in full_method_names:
                last_constr = ele
            else:
                if not isinstance(func_name, str):
                    raise TypeError(f"Expected str for func_name, received {type(func_name)}")
                partial_match = any(func_name.endswith(partial_name) for partial_name in partial_method_names)
                if partial_match:
                    last_constr = ele

        if last_constr is None:
            raise NoSuchCallException(call_node, method_name)
        if not isinstance(last_constr, nodes.Call):
            raise TypeError("last_constr must be astroid.nodes.Call")
        return last_constr

    @raise_as(CallTracerException)
    def get_last_call_kwargs_of_type(self, call_node: nodes.Call, method_name: str | Sequence[str]) -> Optional[EnrichedKwargs]:
        """
        Helper method that calls `get_last_call_of_type`
        and immediately extracts its kwargs.
        """
        constructor = self.get_last_call_of_type(call_node, method_name)
        if constructor is None:
            return None
        kwargs = self._state.node_kwarg_resolver.get(constructor)
        return kwargs


def _is_constructor(node: nodes.Call, constructor_name: str | None) -> bool | None:
    is_constructor = _fast_is_constructor_call(node, constructor_name)
    if is_constructor is not None:
        return is_constructor
    is_constructor = _slow_is_constructor_call(node)
    return is_constructor


def _fast_is_constructor_call(call_node: nodes.Call, constructor_name: str | None) -> bool | None:
    if constructor_name is None:
        return None
    name = _get_name_from_call(call_node)
    name = ".".join(name)
    is_constructor = name == constructor_name
    return is_constructor


def _slow_is_constructor_call(ele: nodes.Call) -> bool | None:
    try:
        inferred = ele.func.infer()
        inferred = next(inferred, None)
    except astroid.InferenceError:
        return None
    if inferred is None:
        return None
    is_constr = isinstance(inferred, nodes.ClassDef)
    return is_constr


def _get_name_from_call(call_node: nodes.Call) -> list[str]:
    """Helper method to get the root of a call."""
    obj_name = list()
    # NOTE: We can make this assumption because of how we preprocess the code.
    if not isinstance(call_node.func, nodes.Name | nodes.Attribute):
        raise TypeError(f"Expected nodes.Name | nodes.Attribute for call_node.func, received {type(call_node.func)}")
    current = call_node.func
    while isinstance(current, nodes.Attribute):
        obj_name.append(current.attrname)
        current = current.expr
    if not isinstance(current, nodes.Name):
        raise TypeError(f"Expected nodes.Name for current, received {type(current)}")
    obj_name.append(current.name)
    obj_name.reverse()
    return obj_name


def _get_named_object(node: NameType) -> Generator[str, None, None]:
    """Helper method to get the full named object."""
    if isinstance(node, nodes.Subscript):
        if not isinstance(node.slice, nodes.Const):
            raise NotImplementedError("Cannot build name with slice", node.slice)
        if not isinstance(node.value, NameType):
            raise TypeError(f"Expected NameType for node.value, received {type(node.value)}")
        keys = _resolve_named_object(node.value)
        yield from keys
        yield format_as_subscript(node.slice.value)
    elif isinstance(node, nodes.Attribute | nodes.AssignAttr):
        if not isinstance(node.expr, NameType):
            raise TypeError(f"Expected NameType for node.expr, received {type(node.expr)}")
        keys = _resolve_named_object(node.expr)
        yield from keys
        yield node.attrname
    elif isinstance(node, nodes.Name | nodes.AssignName):
        yield node.name
    else:
        raise NotImplementedError("Cannot build name with type", node)


def _resolve_named_object(node: NameType) -> Tuple[str, ...]:
    name = _get_named_object(node)
    name = tuple(name)
    return name
