"""
Static resolution of call arguments that guarantees need beyond constants: literal containers, missing-value markers
(e.g., `numpy.nan`), dtypes (e.g., `int` or `numpy.number`), and simple elementwise functions (e.g., `str.lower` or
`lambda x: x * 2`). Nothing of the analyzed program is executed: values are built from literals, and functions are
evaluated by interpreting a small, side-effect-free subset of Python on single values.

Arguments outside of that subset raise a `NotStaticValueError` (a `TypeError`), as they are not static values.
Exceptions raised while evaluating a function on a value raise a `NotImplementedError` instead: Python scalars
do not always behave like the values pandas passes (e.g., NumPy scalars), so the failure does not imply that
the analyzed program fails.
"""

import math
import operator
from collections.abc import Callable
from typing import Any

import astroid.nodes as nodes
import numpy
import pandas

from dille.astroid_tools.types import AstroidName
from dille.tracing.data_tracer import DataTracer


class NotStaticValueError(TypeError):
    """Raised for arguments that are not static values, i.e., that cannot be resolved without executing the program."""


# Attributes that evaluate to a constant, by their fully qualified name (imports are expanded before the analysis).
_CONSTANT_ATTRIBUTES = dict(
    [
        ("numpy.nan", math.nan),
        ("numpy.NaN", math.nan),
        ("numpy.NAN", math.nan),
        ("math.nan", math.nan),
        ("numpy.inf", math.inf),
        ("numpy.Inf", math.inf),
        ("math.inf", math.inf),
        ("pandas.NA", pandas.NA),
        ("pandas.NaT", pandas.NaT),
    ]
)
# Builtins that are safe to call on a single value.
_SAFE_BUILTINS = dict(
    [
        ("str", str),
        ("int", int),
        ("float", float),
        ("bool", bool),
        ("abs", abs),
        ("round", round),
        ("len", len),
        ("min", min),
        ("max", max),
    ]
)
# Builtins that name a dtype.
_DTYPE_BUILTINS = dict([("str", str), ("int", int), ("float", float), ("bool", bool), ("object", object), ("complex", complex)])
# Functions of other modules that are safe to call on a single value, by their fully qualified name.
_SAFE_FUNCTIONS = dict(
    [
        ("math.log", math.log),
        ("math.log1p", math.log1p),
        ("math.sqrt", math.sqrt),
        ("math.exp", math.exp),
        ("math.isnan", math.isnan),
        ("math.floor", math.floor),
        ("math.ceil", math.ceil),
        ("numpy.log", numpy.log),
        ("numpy.log1p", numpy.log1p),
        ("numpy.sqrt", numpy.sqrt),
        ("numpy.exp", numpy.exp),
        ("numpy.abs", numpy.abs),
        ("numpy.round", numpy.round),
        ("numpy.floor", numpy.floor),
        ("numpy.ceil", numpy.ceil),
        ("numpy.isnan", numpy.isnan),
        ("pandas.isna", pandas.isna),
        ("pandas.isnull", pandas.isnull),
        ("pandas.notna", pandas.notna),
        ("pandas.notnull", pandas.notnull),
    ]
)
# Methods that are safe to call on a string value (e.g., `x.lower()` or `str.lower`).
_SAFE_STRING_METHODS = (
    "lower",
    "upper",
    "strip",
    "lstrip",
    "rstrip",
    "title",
    "capitalize",
    "casefold",
    "replace",
    "startswith",
    "endswith",
    "isdigit",
    "isnumeric",
    "isalpha",
    "zfill",
)
_BINARY_OPERATORS = dict(
    [
        ("+", operator.add),
        ("-", operator.sub),
        ("*", operator.mul),
        ("/", operator.truediv),
        ("//", operator.floordiv),
        ("%", operator.mod),
        ("**", operator.pow),
        ("&", operator.and_),
        ("|", operator.or_),
    ]
)
_COMPARISON_OPERATORS = dict(
    [
        ("==", operator.eq),
        ("!=", operator.ne),
        ("<", operator.lt),
        ("<=", operator.le),
        (">", operator.gt),
        (">=", operator.ge),
        ("in", lambda left, right: left in right),
        ("not in", lambda left, right: left not in right),
        ("is", operator.is_),
        ("is not", operator.is_not),
    ]
)
_UNARY_OPERATORS = dict([("-", operator.neg), ("+", operator.pos), ("not", operator.not_)])


def resolve_static_value(data_tracer: DataTracer, *, node: nodes.NodeNG) -> Any:
    """
    Resolves a literal value: a constant, a missing-value marker (`numpy.nan`, `float("nan")`, `pandas.NA`), a signed
    number, or a list, tuple, set, or dict thereof. Names are resolved to the value assigned to them.
    """
    value = _evaluate(data_tracer, node=node, variables=dict())
    return value


def resolve_static_dtype(data_tracer: DataTracer, *, node: nodes.NodeNG) -> Any:
    """
    Resolves a dtype argument to a value that pandas accepts as a dtype: a string (e.g., `"float32"`), a builtin type
    (e.g., `int`), a NumPy type (e.g., `numpy.number`), or a list, tuple, or dict thereof.
    """
    node = resolve_static_node(data_tracer, node=node)
    if isinstance(node, nodes.Const):
        dtype = node.value
        return dtype
    if isinstance(node, nodes.Name) and node.name in _DTYPE_BUILTINS:
        dtype = _DTYPE_BUILTINS[node.name]
        return dtype
    if isinstance(node, nodes.Attribute):
        dtype = _resolve_dtype_attribute(node)
        return dtype
    if isinstance(node, nodes.List | nodes.Tuple):
        dtypes = [resolve_static_dtype(data_tracer, node=element) for element in node.elts]
        return dtypes
    if isinstance(node, nodes.Dict):
        dtypes = dict()
        for key, value in node.items:
            column = resolve_static_value(data_tracer, node=key)
            dtypes[column] = resolve_static_dtype(data_tracer, node=value)
        return dtypes
    raise NotStaticValueError(f"The dtype `{node.as_string()}` is not statically resolvable")


def resolve_static_function(data_tracer: DataTracer, *, node: nodes.NodeNG) -> Callable[[Any], Any]:
    """
    Resolves an elementwise function argument to a Python function: a safe builtin (e.g., `str`), a string method
    (e.g., `str.lower`), or a lambda with one parameter whose body only uses literals, operators, conditional
    expressions, and safe functions. Exceptions raised while evaluating it are reported as `NotImplementedError`.
    """
    node = resolve_static_node(data_tracer, node=node)
    if isinstance(node, nodes.Name) and node.name in _SAFE_BUILTINS:
        function = _guard_evaluation(_SAFE_BUILTINS[node.name])
        return function
    if isinstance(node, nodes.Attribute):
        function = _resolve_function_attribute(node)
        guarded_function = _guard_evaluation(function)
        return guarded_function
    if isinstance(node, nodes.Lambda):
        function = _compile_lambda(data_tracer, node=node)
        return function
    raise NotStaticValueError(f"The function `{node.as_string()}` is not statically evaluable")


def evaluate_static_expression(data_tracer: DataTracer, *, node: nodes.NodeNG, variables: dict[str, Any]) -> Any:
    """
    Evaluates an expression in which `variables` are the only free names (e.g., a predicate on a column's values),
    with the same restrictions as the body of a lambda in `resolve_static_function`.
    """
    value = _guarded_evaluate(data_tracer, node=node, variables=variables)
    return value


def resolve_static_node(data_tracer: DataTracer, *, node: nodes.NodeNG) -> nodes.NodeNG:
    """Resolves a name to the value assigned to it, leaving builtins (which are never assigned) as they are."""
    if not isinstance(node, AstroidName):
        return node
    is_builtin = node.name in _DTYPE_BUILTINS or node.name in _SAFE_BUILTINS
    if is_builtin:
        return node
    value = data_tracer.resolve_to_assigned_value_node(node)
    if not isinstance(value, nodes.NodeNG):
        raise NotStaticValueError(f"The name `{node.as_string()}` does not resolve to a value")
    return value


def _compile_lambda(data_tracer: DataTracer, *, node: nodes.Lambda) -> Callable[[Any], Any]:
    arguments = node.args
    has_one_parameter = (
        len(arguments.args) == 1
        and arguments.vararg is None
        and arguments.kwarg is None
        and len(arguments.kwonlyargs) == 0
        and len(arguments.posonlyargs) == 0
    )
    if not has_one_parameter:
        raise NotStaticValueError("Only lambdas with a single parameter are statically evaluable")
    parameter = arguments.args[0].name
    body = node.body

    def __compile_lambda_function(value: Any) -> Any:
        variables = dict([(parameter, value)])
        result = _guarded_evaluate(data_tracer, node=body, variables=variables)
        return result

    return __compile_lambda_function


def _guard_evaluation(function: Callable[..., Any]) -> Callable[[Any], Any]:
    def __guard_evaluation_function(value: Any) -> Any:
        try:
            result = function(value)
        except Exception as ex:
            raise NotImplementedError(f"Evaluating the function on {value!r} raised {ex!r}") from ex
        return result

    return __guard_evaluation_function


def _guarded_evaluate(data_tracer: DataTracer, *, node: nodes.NodeNG, variables: dict[str, Any]) -> Any:
    try:
        result = _evaluate(data_tracer, node=node, variables=variables)
    except (NotStaticValueError, NotImplementedError):
        # The expression is not static, or a function already reported its failure.
        raise
    except Exception as ex:
        raise NotImplementedError(f"Evaluating `{node.as_string()}` raised {ex!r}") from ex
    return result


def _evaluate(data_tracer: DataTracer, *, node: nodes.NodeNG, variables: dict[str, Any]) -> Any:
    """Interprets a side-effect-free expression, in which `variables` are the only names that are not resolved."""
    if isinstance(node, nodes.Name) and node.name in variables:
        value = variables[node.name]
        return value
    node = resolve_static_node(data_tracer, node=node)
    match node:
        case nodes.Const():
            value = node.value
        case nodes.Attribute():
            value = _resolve_constant_attribute(node)
        case nodes.List():
            value = [_evaluate(data_tracer, node=element, variables=variables) for element in node.elts]
        case nodes.Tuple():
            value = tuple(_evaluate(data_tracer, node=element, variables=variables) for element in node.elts)
        case nodes.Set():
            value = {_evaluate(data_tracer, node=element, variables=variables) for element in node.elts}
        case nodes.Dict():
            value = dict()
            for key, item in node.items:
                value[_evaluate(data_tracer, node=key, variables=variables)] = _evaluate(
                    data_tracer, node=item, variables=variables
                )
        case nodes.UnaryOp() if node.op in _UNARY_OPERATORS:
            operand = _evaluate(data_tracer, node=node.operand, variables=variables)
            value = _UNARY_OPERATORS[node.op](operand)
        case nodes.BinOp() if node.op in _BINARY_OPERATORS:
            left = _evaluate(data_tracer, node=node.left, variables=variables)
            right = _evaluate(data_tracer, node=node.right, variables=variables)
            value = _BINARY_OPERATORS[node.op](left, right)
        case nodes.BoolOp():
            value = _evaluate_bool_op(data_tracer, node=node, variables=variables)
        case nodes.Compare():
            value = _evaluate_comparison(data_tracer, node=node, variables=variables)
        case nodes.IfExp():
            test = _evaluate(data_tracer, node=node.test, variables=variables)
            branch = node.body if test else node.orelse
            value = _evaluate(data_tracer, node=branch, variables=variables)
        case nodes.Subscript():
            container = _evaluate(data_tracer, node=node.value, variables=variables)
            key = _evaluate(data_tracer, node=node.slice, variables=variables)
            value = container[key]
        case nodes.Call():
            value = _evaluate_call(data_tracer, node=node, variables=variables)
        case _:
            raise NotStaticValueError(f"`{node.as_string()}` is not statically evaluable")
    return value


def _evaluate_bool_op(data_tracer: DataTracer, *, node: nodes.BoolOp, variables: dict[str, Any]) -> Any:
    """Mirrors the short-circuiting of `and` and `or`, which return one of their operands."""
    value = None
    for operand in node.values:
        value = _evaluate(data_tracer, node=operand, variables=variables)
        is_decided = (node.op == "and" and not value) or (node.op == "or" and value)
        if is_decided:
            return value
    return value


def _evaluate_comparison(data_tracer: DataTracer, *, node: nodes.Compare, variables: dict[str, Any]) -> bool:
    left = _evaluate(data_tracer, node=node.left, variables=variables)
    for operator_name, right_node in node.ops:
        if operator_name not in _COMPARISON_OPERATORS:
            raise NotStaticValueError(f"The comparison {operator_name!r} is not statically evaluable")
        right = _evaluate(data_tracer, node=right_node, variables=variables)
        holds = _COMPARISON_OPERATORS[operator_name](left, right)
        if not holds:
            # A chained comparison holds only if every comparison does.
            return False
        left = right
    # Every comparison of the chain holds.
    return True


def _evaluate_call(data_tracer: DataTracer, *, node: nodes.Call, variables: dict[str, Any]) -> Any:
    """Evaluates calls of safe builtins and functions, and of string methods on an evaluable receiver."""
    if node.keywords:
        raise NotStaticValueError("Calls with keyword arguments are not statically evaluable")
    arguments = [_evaluate(data_tracer, node=argument, variables=variables) for argument in node.args]
    func = node.func
    if isinstance(func, nodes.Name) and func.name in _SAFE_BUILTINS and func.name not in variables:
        result = _SAFE_BUILTINS[func.name](*arguments)
        return result
    if not isinstance(func, nodes.Attribute):
        raise NotStaticValueError(f"The call `{node.as_string()}` is not statically evaluable")
    dotted_name = _get_dotted_name(func)
    if dotted_name in _SAFE_FUNCTIONS:
        result = _SAFE_FUNCTIONS[dotted_name](*arguments)
        return result
    if dotted_name is not None and dotted_name.startswith("str."):
        function = _resolve_function_attribute(func)
        result = function(*arguments)
        return result
    if func.attrname not in _SAFE_STRING_METHODS:
        raise NotStaticValueError(f"The call `{node.as_string()}` is not statically evaluable")
    receiver = _evaluate(data_tracer, node=func.expr, variables=variables)
    if not isinstance(receiver, str):
        raise NotStaticValueError(f"String methods are not evaluable on {receiver!r}")
    method = getattr(receiver, func.attrname)
    result = method(*arguments)
    return result


def _resolve_constant_attribute(node: nodes.Attribute) -> Any:
    dotted_name = _get_dotted_name(node)
    if dotted_name not in _CONSTANT_ATTRIBUTES:
        raise NotStaticValueError(f"`{node.as_string()}` is not a statically known constant")
    value = _CONSTANT_ATTRIBUTES[dotted_name]
    return value


def _resolve_function_attribute(node: nodes.Attribute) -> Callable[..., Any]:
    dotted_name = _get_dotted_name(node)
    if dotted_name in _SAFE_FUNCTIONS:
        function = _SAFE_FUNCTIONS[dotted_name]
        return function
    is_string_method = dotted_name is not None and dotted_name.startswith("str.") and node.attrname in _SAFE_STRING_METHODS
    if not is_string_method:
        raise NotStaticValueError(f"The function `{node.as_string()}` is not statically evaluable")
    function = getattr(str, node.attrname)
    return function


def _resolve_dtype_attribute(node: nodes.Attribute) -> Any:
    """Resolves dtypes such as `numpy.float32` or `numpy.number`, which are attributes of NumPy."""
    dotted_name = _get_dotted_name(node)
    if dotted_name is None or not dotted_name.startswith("numpy.") or dotted_name.count(".") != 1:
        raise NotStaticValueError(f"The dtype `{node.as_string()}` is not statically resolvable")
    dtype = getattr(numpy, node.attrname, None)
    if not isinstance(dtype, type):
        raise NotStaticValueError(f"`{node.as_string()}` is not a NumPy type")
    return dtype


def _get_dotted_name(node: nodes.Attribute) -> str | None:
    """Returns the dotted name of an attribute chain on a name (e.g., `numpy.nan`), or `None` for other chains."""
    parts = list()
    current = node
    while isinstance(current, nodes.Attribute):
        parts.append(current.attrname)
        current = current.expr
    if not isinstance(current, nodes.Name):
        # The chain is not rooted in a name (e.g., `"a".lower`).
        return None
    parts.append(current.name)
    parts.reverse()
    dotted_name = ".".join(parts)
    return dotted_name
