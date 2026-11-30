import ast
from copy import deepcopy

from dille.ast_transformation.steps.trace_decorator import trace_new_nodes

_INPLACE_KEY = "inplace"


class InplaceToExplicitAssignment(ast.NodeTransformer):

    @trace_new_nodes
    def visit_Expr(self, node: ast.Expr) -> ast.stmt:
        # Various APIs use syntactic sugar like `df.drop(X, inplace=True)`
        # which is equivalent to `df = df.drop(X)`. This step transforms
        # the former to the latter for uniform processing. Only expression
        # statements are transformed, as an assignment cannot replace a call
        # that is part of an expression (e.g., `x = df.drop(X, inplace=False)`).
        # Mutations without an `inplace` argument (e.g., `df.pop("a")`, `df.index = ...`, or `df.loc[i] = ...`) are
        # not rewritten, so the analysis keeps the frame as it was before them (#74).
        if not isinstance(node.value, ast.Call) or not _is_inplace_call(node.value):
            return node
        new_assign = _to_explicit_assignment(node.value)
        return new_assign


def _is_inplace_call(call: ast.Call) -> bool:
    inplace_keyword = next((kw for kw in call.keywords if kw.arg == _INPLACE_KEY), None)
    if inplace_keyword is None:
        return False  # Calls without the keyword are not in place by default.
    # The call is not in place when this is explicitly disabled (e.g., `inplace=False`). Other values
    # (e.g., a variable) cannot be resolved statically, in which case we assume the call is in place.
    is_disabled = isinstance(inplace_keyword.value, ast.Constant) and not inplace_keyword.value.value
    is_inplace = not is_disabled
    return is_inplace


def _to_explicit_assignment(call: ast.Call) -> ast.Assign:
    func = call.func
    if not isinstance(func, ast.Attribute):
        raise TypeError("Expected ast.Attribute, not", type(func))
    target_name = func.value
    if not isinstance(target_name, ast.Name | ast.Subscript | ast.Attribute):
        raise TypeError("Expected ast.Name | ast.Subscript | ast.Attribute, received", type(target_name))
    new_target = deepcopy(target_name)
    new_function = deepcopy(call)
    new_function.keywords = [kw for kw in new_function.keywords if kw.arg != _INPLACE_KEY]
    new_assign = ast.Assign(targets=[new_target], value=new_function)
    return new_assign
