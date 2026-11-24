"""Helpers that statically resolve the values of arguments from `EnrichedKwargs`."""

from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.util.check_type import check_type


def is_given(kwargs: EnrichedKwargs, *, keyword: str) -> bool:
    """Tests whether an argument is explicitly set to something other than `None`."""
    is_default = kwargs.is_default_kwarg(keyword=keyword)
    if is_default:
        # A default argument is not given by the caller.
        return False
    value = kwargs.get_value(keyword=keyword)
    is_none = isinstance(value, nodes.Const) and value.value is None
    is_given_value = not is_none
    return is_given_value


def argument_equals(kwargs: EnrichedKwargs, *, keyword: str, expected: Any) -> bool:
    """
    Tests whether an argument (or its default) is a constant that equals `expected`, like `constructor_value_is` does
    for the arguments of a constructor. Arguments that are not constants raise a `NotImplementedError`.
    """
    value = kwargs.get_const(keyword=keyword)
    is_expected = value == expected
    return is_expected


def is_literal(value: nodes.NodeNG) -> bool:
    """Tests whether a value is a literal constant or container, whose values are not traced."""
    is_literal_value = isinstance(value, nodes.Const | nodes.List | nodes.Tuple | nodes.Set | nodes.Dict)
    return is_literal_value


def get_const_or_sequence(kwargs: EnrichedKwargs, *, keyword: str) -> Any:
    """Resolves a constant argument, or a list or tuple of constants (also when assigned to a variable) as a list."""
    # TODO: This should probably be integrated into Kwargs.
    try:
        value = kwargs.get_const(keyword=keyword)
    except NotImplementedError:
        value = get_const_sequence(kwargs, keyword=keyword)
    return value


def get_const_sequence(kwargs: EnrichedKwargs, *, keyword: str) -> list[Any]:
    """Resolves a list or tuple of constants (also when assigned to a variable) as a list."""
    sequence = kwargs.get_value(keyword=keyword)
    is_sequence = isinstance(sequence, nodes.List | nodes.Tuple)
    if not is_sequence or not all(isinstance(element, nodes.Const) for element in sequence.elts):
        raise TypeError(f"Argument {keyword!r} is not a constant or a sequence of constants")
    values = [element.value for element in sequence.elts]
    return values


def get_literal(kwargs: EnrichedKwargs, *, keyword: str) -> Any:
    """
    Resolves a literal argument (also when assigned to a variable) to a plain Python object: a constant, a list of
    constants (from a list or tuple), or a dict of constants. Default arguments are returned as they are. Other
    arguments raise a `TypeError`, as they are not literals.
    """
    if kwargs.is_default_kwarg(keyword=keyword):
        literal = kwargs.get_const(keyword=keyword)
        return literal
    value = kwargs.get_value(keyword=keyword)
    match value:
        case nodes.Const():
            literal = value.value
        case nodes.List() | nodes.Tuple():
            literal = get_const_sequence(kwargs, keyword=keyword)
        case nodes.Dict():
            literal = get_const_dict(kwargs, keyword=keyword)
        case _:
            raise TypeError(f"Argument {keyword!r} is not a literal, received `{value.as_string()}`")
    return literal


def get_const_dict(kwargs: EnrichedKwargs, *, keyword: str) -> dict[Any, Any]:
    """Resolves a dict of constants (also when assigned to a variable)."""
    value = kwargs.get_value(keyword=keyword, node_type=nodes.Dict)
    mapping = dict()
    for key, item in value.items:
        key = check_type(key, nodes.Const)
        item = check_type(item, nodes.Const)
        mapping[key.value] = item.value
    return mapping
