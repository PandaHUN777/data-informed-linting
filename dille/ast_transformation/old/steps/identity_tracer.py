import ast

from dille.ast_transformation.old.origin import (
    NodeOrigin,
    NodeTrace,
    SourceSpan,
    TraceDerivation,
    get_trace,
    is_traceable,
    set_trace,
)


class IdentityTracer(ast.NodeTransformer):
    """
    Doesn't transform anything, but marks every node in the (untransformed) tree as its own origin,
    which allows nodes in the transformed tree to be traced back to the original source code.
    """

    def visit(self, node: ast.AST) -> ast.AST:
        self._trace(node, None)
        return node

    def _trace(self, node: ast.AST, parent_origin: NodeOrigin | None) -> None:
        origin = self._get_or_create_origin(node, parent_origin)
        for child in ast.iter_child_nodes(node):
            self._trace(child, origin)

    def _get_or_create_origin(self, node: ast.AST, parent_origin: NodeOrigin | None) -> NodeOrigin | None:
        existing_trace = get_trace(node)
        if existing_trace is not None:
            return existing_trace.origin
        span = SourceSpan.of(node)
        if not is_traceable(node) or span is None:
            # The node has no position, so it cannot be traced.
            return None
        origin = NodeOrigin(node_type=type(node).__name__, span=span, parent=parent_origin)
        trace = NodeTrace(origin=origin, derivation=TraceDerivation.IDENTITY, traced_by=type(self).__name__)
        set_trace(node, trace)
        return origin
