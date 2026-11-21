from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.function_interface import FunctionInterface


@dataclass
class Kwarg:
    """
    Represents a single keyword argument and whether its value is a default.

    Attributes:
        value (Any): The value of the keyword argument.
        is_default (bool): True if ``value`` came from a default rather than
            being supplied explicitly. Defaults to False.
    """

    value: Any
    is_default: bool = False


class Kwargs:
    """
    Data class that stores keyword arguments.
    """

    def __init__(self, kwargs: dict[str, Kwarg]):
        self._kwargs: dict[str, Kwarg] = kwargs

    def get(self, *, keyword: str) -> Any:
        """
        Returns the argument associated with the specified keyword.
        Raises an exception if the requested keyword is not an
        `astroid.nodes.NodeNG` object.
        """
        argument = self._get_value(keyword)
        if not _is_astroid_kwarg_entry(argument):
            raise KeyError(f"Requested argument '{keyword}' is not an astroid object; received:", argument)
        return argument

    def _get_value(self, keyword: str) -> Any:
        if not self.has(keyword=keyword):
            raise KeyError(f"Requested keyword '{keyword}' does not exist. Known keywords are: {list(self.keywords())}")
        argument = self._kwargs[keyword]
        return argument.value

    def get_const(self, *, keyword: str) -> Any:
        argument = self._get_value(keyword)
        if isinstance(argument, nodes.Const):
            return argument.value
        elif _is_astroid_kwarg_entry(argument):
            raise NotImplementedError(
                f"Getting constant for keyword `{keyword}` yielded an unexpected astroid object:", argument
            )
        else:
            return argument

    def has(self, *, keyword: str) -> bool:
        has_key = keyword in self._kwargs
        return has_key

    def is_default_kwarg(self, *, keyword: str) -> bool:
        """
        Returns true if the parameter is not explicitly set by the caller and
        its value is derived from the method's default values.
        """
        is_default = keyword not in self._kwargs or self._kwargs[keyword].is_default
        return is_default

    def keywords(self) -> Sequence[str]:
        return list(self._kwargs.keys())


def _is_astroid_kwarg_entry(val):
    _is_astroid_kwarg_entry = isinstance(val, nodes.NodeNG) or (
        isinstance(val, Sequence) and all(isinstance(ele, nodes.NodeNG) for ele in val)
    )
    return _is_astroid_kwarg_entry


def build_kwargs_from_call(call_node: nodes.Call, interface: FunctionInterface, set_defaults: bool) -> Kwargs:
    """Factory method to build a Kwargs object."""
    result = dict()

    # Handle positional arguments
    vararg_values = list()
    for i, arg_node in enumerate(call_node.args):
        if i < len(interface.args):
            result[interface.args[i]] = Kwarg(arg_node)
        elif interface.varargs:
            # Could be part of *args
            vararg_values.append(arg_node)
    if interface.varargs is not None:
        result.setdefault(interface.varargs, Kwarg(value=vararg_values, is_default=len(vararg_values) == 0))

    # Handle keyword arguments
    # TODO: Dict unpacking (`func(**params)`) is not supported. When the interface has no `**kwargs`
    # parameter (as is the case for scikit-learn constructors), the unpacked keyword (`keyword.arg is None`)
    # matches none of the branches below and is silently dropped, after which the defaults are filled in.
    # Rules then evaluate the defaults instead of the values in `params`, causing false positives (e.g.,
    # `KNeighborsClassifier(**{"p": 3})` is reported by KNC-0004 as if `p=2`) and false negatives (e.g.,
    # `RandomForestClassifier(**{"n_estimators": 0})` is not reported). Starred positional arguments
    # (`func(*args)`) aren't supported either: the whole `Starred` node is bound to a single parameter.
    # A minimal solution is to mark the affected arguments as unknown so rules skip them; a full solution
    # resolves the unpacked values through the data tracer.
    for keyword in call_node.keywords:
        if keyword.arg is None and interface.varkw:
            # This is a **kwargs usage: func(**some_dict)
            result.setdefault(interface.varkw, []).append(Kwarg(keyword.value))
        elif keyword.arg in interface.kwonlyargs or keyword.arg in interface.args:
            result[keyword.arg] = Kwarg(keyword.value)
        elif interface.varkw:
            # Possibly belongs to **kwargs
            result.setdefault(interface.varkw, []).append(Kwarg(keyword.value))

    # Handle default arguments
    if set_defaults:
        for keyword, value in interface.defaults.items():
            if keyword in result:
                continue
            result[keyword] = Kwarg(value, is_default=True)

    # Set `self` keyword if there is one.
    if interface.self is not None:
        int_self = call_node.func
        if not isinstance(int_self, nodes.Attribute):
            raise NotImplementedError("Extract self argument type", int_self)
        int_self = int_self.expr
        result[interface.self] = Kwarg(int_self)

    kwargs = Kwargs(result)

    return kwargs
