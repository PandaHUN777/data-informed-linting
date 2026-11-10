"""
Specifies how the origin of AST nodes (i.e., their corresponding node in the untransformed
source) is traced through the old AST transformations by `IdentityTracer` and `trace_new_nodes`.
"""

import ast
from copy import deepcopy

from dille.ast_transformation.old.origin import SourceSpan, TraceDerivation, get_trace
from dille.ast_transformation.old.steps.identity_tracer import IdentityTracer
from dille.ast_transformation.old.steps.trace_decorator import trace_new_nodes


class CallRebuilder(ast.NodeTransformer):
    """
    Toy transformer that mimics `CallArgumentExtractor`: it extracts the first
    argument of a call into a separate assignment and rebuilds the call.
    """

    @trace_new_nodes
    def visit_Assign(self, node: ast.Assign) -> list[ast.stmt]:
        call = node.value
        extracted = ast.Assign(targets=[ast.Name(id="_tmp", ctx=ast.Store())], value=call.args[0])
        # Reuses the `ast.Load` instance that `ast.parse` shares between all nodes, as it has no meaningful parent.
        new_argument = ast.Name(id="_tmp", ctx=call.func.ctx)
        new_call = ast.Call(func=call.func, args=[new_argument], keywords=list())
        new_assign = ast.Assign(targets=[ast.Name(id="_new", ctx=ast.Store())], value=new_call)
        new_nodes = [extracted, new_assign]
        return new_nodes


class FunctionRenamer(ast.NodeTransformer):
    """Toy transformer that replaces the function of calls in assignments with a new name, in place."""

    @trace_new_nodes
    def visit_Assign(self, node: ast.Assign) -> ast.Assign:
        node.value.func = ast.Name(id="renamed", ctx=ast.Load())
        return node


class AliasExpander(ast.NodeTransformer):
    """Toy transformer that mimics `ImportExpander`, replacing names with new (dotted) names."""

    @trace_new_nodes
    def visit_Name(self, node: ast.Name) -> ast.Name:
        new_name = ast.Name(id=f"module.{node.id}", ctx=node.ctx)
        return new_name


class RecursiveCallRebuilder(ast.NodeTransformer):
    """
    Toy transformer that mimics `CallArgumentExtractor`'s recursion: extracted
    assignments are visited again (and thus rebuilt) before the outer visit returns.
    """

    def __init__(self) -> None:
        self._counter = 0

    @trace_new_nodes
    def visit_Assign(self, node: ast.Assign) -> ast.stmt | list[ast.stmt]:
        call = node.value
        if not isinstance(call, ast.Call) or len(call.args) == 0 or isinstance(call.args[0], ast.Name):
            return node
        name = f"_tmp_{self._counter}"
        self._counter += 1
        extracted = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=call.args[0])
        new_call = ast.Call(func=call.func, args=[ast.Name(id=name, ctx=ast.Load())], keywords=list())
        new_assign = ast.Assign(targets=node.targets, value=new_call)
        expanded = self.visit(extracted)
        expanded = expanded if isinstance(expanded, list) else [expanded]
        new_nodes = [*expanded, new_assign]
        return new_nodes


class ExpressionWrapper(ast.NodeTransformer):
    """Toy transformer that mimics `ExpressionToAssignment`."""

    @trace_new_nodes
    def visit_Expr(self, node: ast.Expr) -> ast.Assign:
        new_assign = ast.Assign(targets=[ast.Name(id="_result", ctx=ast.Store())], value=node.value)
        return new_assign


def _parse_and_trace(source: str) -> ast.Module:
    tree = ast.parse(source)
    traced_tree = IdentityTracer().visit(tree)
    return traced_tree


def _positioned_nodes(tree: ast.AST) -> list[ast.AST]:
    positioned = [node for node in ast.walk(tree) if "lineno" in type(node)._attributes]
    return positioned


def _span_of_unparsed(tree: ast.AST, code: str) -> SourceSpan:
    """Returns the span of the unique node in `tree` that unparses to `code`."""
    matches = [SourceSpan.of(node) for node in _positioned_nodes(tree) if ast.unparse(node) == code]
    assert len(matches) == 1, f"Expected exactly one node matching {code!r}, found {len(matches)}."
    span = matches[0]
    return span


class TestIdentityTracer:
    def test_marks_every_positioned_node_as_its_own_origin(self) -> None:
        tree = _parse_and_trace("x = f(g(1), k=h(2))\nif x:\n    y = x.attr[0]\n")

        for node in _positioned_nodes(tree):
            trace = get_trace(node)
            assert trace is not None, ast.dump(node)
            assert trace.derivation == TraceDerivation.IDENTITY
            assert trace.is_exact
            assert trace.origin.node_type == type(node).__name__
            assert trace.origin.span == SourceSpan.of(node)

    def test_links_each_origin_to_the_origin_of_its_parent(self) -> None:
        tree = _parse_and_trace("x = f(1)\n")
        assign = tree.body[0]
        assert isinstance(assign, ast.Assign) and isinstance(assign.value, ast.Call)
        call = assign.value

        assert get_trace(call.func).origin.parent == get_trace(call).origin
        assert get_trace(call).origin.parent == get_trace(assign).origin
        # The module has no position, so top-level statements have no parent origin.
        assert get_trace(assign).origin.parent is None

    def test_does_not_trace_unpositioned_nodes(self) -> None:
        # Note that `ast.parse` shares a single `ast.Load()` / `ast.Add()` instance
        # between all nodes, so tracing those would be meaningless.
        tree = _parse_and_trace("x = a + b\n")
        assign = tree.body[0]
        assert isinstance(assign, ast.Assign) and isinstance(assign.value, ast.BinOp)

        assert get_trace(tree) is None
        assert get_trace(assign.value.op) is None
        assert get_trace(assign.value.left.ctx) is None


class TestTraceNewNodes:
    def test_preserves_traces_of_copied_nodes(self) -> None:
        tree = _parse_and_trace("x = f(1)\n")
        call = tree.body[0].value

        copied_call = deepcopy(call)

        assert get_trace(copied_call) == get_trace(call)
        assert get_trace(copied_call.func) == get_trace(call.func)

    def test_never_overwrites_traces_of_reused_nodes(self) -> None:
        tree = _parse_and_trace("x = f(g(1))\n")

        transformed = CallRebuilder().visit(tree)

        extracted = transformed.body[0]
        assert isinstance(extracted, ast.Assign) and isinstance(extracted.value, ast.Call)
        reused_call_trace = get_trace(extracted.value)
        assert reused_call_trace.derivation == TraceDerivation.IDENTITY
        assert reused_call_trace.origin.span == SourceSpan(lineno=1, col_offset=6, end_lineno=1, end_col_offset=10)

    def test_infers_origin_of_rebuilt_node_from_the_original_parent_of_a_reused_child(self) -> None:
        source = "x = f(g(1))\n"
        tree = _parse_and_trace(source)
        original_call_span = _span_of_unparsed(ast.parse(source), "f(g(1))")

        transformed = CallRebuilder().visit(tree)

        rebuilt_call = transformed.body[1].value
        assert isinstance(rebuilt_call, ast.Call)
        trace = get_trace(rebuilt_call)
        assert trace.derivation == TraceDerivation.STRUCTURAL
        assert not trace.is_exact
        assert trace.origin.span == original_call_span
        assert trace.origin.node_type == "Call"

    def test_infers_origin_of_rebuilt_node_from_the_original_parent_of_a_rebuilt_child(self) -> None:
        source = "x = f(g(1))\n"
        tree = _parse_and_trace(source)
        statement_span = _span_of_unparsed(ast.parse(source), source.strip())

        transformed = CallRebuilder().visit(tree)

        # `_new = f(_tmp)` contains no original nodes, but its rebuilt call corresponds to `f(g(1))`,
        # whose original parent is the assignment `x = f(g(1))`.
        new_assign = transformed.body[1]
        trace = get_trace(new_assign)
        assert trace.derivation == TraceDerivation.STRUCTURAL
        assert trace.origin.span == statement_span

    def test_infers_origin_of_rebuilt_node_from_the_node_its_child_belonged_to_before_the_visit(self) -> None:
        source = "x = f(g(1))\n"
        tree = _parse_and_trace(source)
        original_call_span = _span_of_unparsed(ast.parse(source), "f(g(1))")
        # The new function name doesn't correspond to an original node, so only the call it belonged to reveals the origin.
        renamed = FunctionRenamer().visit(tree)
        assert get_trace(renamed.body[0].value.func).derivation == TraceDerivation.CONTEXT

        transformed = CallRebuilder().visit(renamed)

        rebuilt_call = transformed.body[1].value
        trace = get_trace(rebuilt_call)
        assert trace.derivation == TraceDerivation.STRUCTURAL
        assert trace.origin.span == original_call_span

    def test_infers_origin_of_replacement_node_from_the_visited_node(self) -> None:
        source = "rf = RF()\n"
        tree = _parse_and_trace(source)
        alias_span = _span_of_unparsed(ast.parse(source), "RF")

        transformed = AliasExpander().visit(tree)

        expanded_name = transformed.body[0].value.func
        assert isinstance(expanded_name, ast.Name) and expanded_name.id == "module.RF"
        trace = get_trace(expanded_name)
        assert trace.derivation == TraceDerivation.STRUCTURAL
        assert trace.origin.span == alias_span

    def test_assigns_origin_of_visited_node_to_new_node_without_structural_match(self) -> None:
        source = "x = f(g(1))\n"
        tree = _parse_and_trace(source)
        statement_span = _span_of_unparsed(ast.parse(source), source.strip())

        transformed = CallRebuilder().visit(tree)

        # `_tmp = g(1)` contains a reused call, but its original parent is a call, not a statement.
        extracted = transformed.body[0]
        trace = get_trace(extracted)
        assert trace.derivation == TraceDerivation.CONTEXT
        assert trace.origin.span == statement_span

    def test_assigns_origin_of_nearest_traced_ancestor_to_new_nested_nodes(self) -> None:
        source = "x = f(g(1))\n"
        tree = _parse_and_trace(source)
        original_call_span = _span_of_unparsed(ast.parse(source), "f(g(1))")

        transformed = CallRebuilder().visit(tree)

        new_argument = transformed.body[1].value.args[0]
        trace = get_trace(new_argument)
        assert trace.derivation == TraceDerivation.CONTEXT
        assert trace.origin.span == original_call_span

    def test_infers_origin_of_new_statement_from_the_original_statement_of_a_reused_child(self) -> None:
        source = "f(x)\n"
        tree = _parse_and_trace(source)
        expression_span = SourceSpan.of(tree.body[0])

        transformed = ExpressionWrapper().visit(tree)

        new_assign = transformed.body[0]
        assert isinstance(new_assign, ast.Assign)
        trace = get_trace(new_assign)
        assert trace.derivation == TraceDerivation.STRUCTURAL
        assert trace.origin.span == expression_span
        assert trace.origin.node_type == "Expr"

    def test_lets_the_enclosing_visit_trace_nodes_created_by_nested_visits(self) -> None:
        source = "x = f(g(1))\n"
        tree = _parse_and_trace(source)
        original_tree = ast.parse(source)

        transformed = RecursiveCallRebuilder().visit(tree)

        # Every node received an origin from the original source; no placeholder origins.
        for node in _positioned_nodes(transformed):
            trace = get_trace(node)
            assert trace is not None, ast.dump(node)
            assert trace.origin.span is not None
        rebuilt_calls = {ast.unparse(node.func): node for node in ast.walk(transformed) if isinstance(node, ast.Call)}
        assert get_trace(rebuilt_calls["g"]).origin.span == _span_of_unparsed(original_tree, "g(1)")
        assert get_trace(rebuilt_calls["f"]).origin.span == _span_of_unparsed(original_tree, "f(g(1))")

    def test_leaves_new_nodes_untraced_when_no_origin_is_known(self) -> None:
        # This tree is built from scratch, so none of its nodes stem from the original source.
        untraced_tree = ast.Module(
            body=[ast.Expr(value=ast.Call(func=ast.Name(id="f", ctx=ast.Load()), args=list(), keywords=list()))],
            type_ignores=list(),
        )

        transformed = ExpressionWrapper().visit(untraced_tree)

        for node in ast.walk(transformed):
            assert get_trace(node) is None, ast.dump(node)
