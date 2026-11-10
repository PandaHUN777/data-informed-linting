"""
Traces the origin of new AST nodes through the (old) AST transformations, such that nodes in the
transformed tree can be traced back to the respective node in the original (untransformed) tree.
"""

import ast
from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any, Optional

from dille.ast_transformation.old.origin import NodeOrigin, NodeTrace, TraceDerivation, get_trace, is_traceable, set_trace


class ParentSnapshot:
    """Captures the parent of every node in a tree, such that they can be looked up after the tree is transformed."""

    def __init__(self, root: Optional[ast.AST] = None) -> None:
        # Keeps references to the children, such that new nodes cannot reuse their IDs while the snapshot exists.
        self._parents: dict[int, tuple[ast.AST, ast.AST]] = dict()
        if root is None:
            return
        for parent in ast.walk(root):
            for child in ast.iter_child_nodes(parent):
                self._parents[id(child)] = (child, parent)

    def get_parent(self, child: ast.AST) -> Optional[ast.AST]:
        """Returns the child's parent at the time of the snapshot, or `None` if the child wasn't in the tree."""
        entry = self._parents.get(id(child))
        if entry is None or entry[0] is not child:
            # The child was created after the snapshot.
            return None
        parent = entry[1]
        return parent


def trace_new_nodes(func: Callable[..., Any]) -> Callable[..., Any]:
    """
    Decorates the visit methods of `ast.NodeTransformer`s such that every node returned by the visit
    method that has no origin yet (i.e., the nodes it created) receives one. A single returned node that
    replaces the visited node (i.e., one of the same node type, or a statement that replaces a statement)
    corresponds to the visited node's origin.
    Other new nodes are traced with `trace_untraced_nodes`, where the visited node's origin is the context,
    and the visited tree, as it was before the visit, reveals which node a rebuilt node replaces.
    """
    transformer_name = _get_transformer_name(func)

    @wraps(func)
    def __trace_new_nodes_wrapper(*args: Any, **kwargs: Any) -> Any:
        visited_node = _get_visited_node(args)
        visited_trace = get_trace(visited_node)
        previous_parents = ParentSnapshot(visited_node)
        new_nodes = func(*args, **kwargs)
        if isinstance(new_nodes, ast.AST):
            _trace_replacement(new_nodes, visited_node, visited_trace, transformer_name)
        output_nodes = new_nodes if isinstance(new_nodes, list) else [new_nodes]
        context = visited_trace.origin if visited_trace is not None else None
        for output_node in output_nodes:
            if not isinstance(output_node, ast.AST):
                continue
            trace_untraced_nodes(output_node, context=context, traced_by=transformer_name, previous_parents=previous_parents)
        return new_nodes

    return __trace_new_nodes_wrapper


def trace_untraced_nodes(
    root: ast.AST,
    *,
    context: Optional[NodeOrigin],
    traced_by: str,
    previous_parents: Optional[ParentSnapshot] = None,
) -> None:
    """
    Assigns an origin to every untraced node in the tree rooted at `root`. Such a node:
    1. structurally corresponds to the node that one of its children belonged to before the transformation
       (see `previous_parents`), or to the original parent of one of its children. This requires that the
       parent corresponds to its origin and is of the same node type (e.g., a call that is rebuilt from the
       function of a call), or that both are statements (e.g., an assignment that replaces an expression);
    2. otherwise, inherits the origin of its nearest traced ancestor in the tree;
    3. otherwise, inherits the `context` origin.
    Nodes for which none of these apply remain untraced, so an enclosing transformation can trace them.
    """
    if previous_parents is None:
        previous_parents = ParentSnapshot()
    _trace_structurally(root, previous_parents, traced_by)
    _trace_contextually(root, context, traced_by)


def _get_transformer_name(func: Callable[..., Any]) -> str:
    qualified_name_parts = func.__qualname__.split(".")
    transformer_name = qualified_name_parts[-2] if len(qualified_name_parts) > 1 else func.__qualname__
    return transformer_name


def _get_visited_node(args: Sequence[Any]) -> ast.AST:
    passed_nodes = [arg for arg in args if isinstance(arg, ast.AST)]
    if len(passed_nodes) == 0:
        raise ValueError("passed arguments must have at least one AST object")
    visited_node = passed_nodes[0]
    return visited_node


def _trace_replacement(new_node: ast.AST, visited_node: ast.AST, visited_trace: NodeTrace | None, traced_by: str) -> None:
    if new_node is visited_node or get_trace(new_node) is not None or not is_traceable(new_node):
        return
    if visited_trace is None or not visited_trace.corresponds_to_origin:
        return
    if not _types_correspond(type(new_node), type(visited_node).__name__):
        return
    trace = NodeTrace(origin=visited_trace.origin, derivation=TraceDerivation.STRUCTURAL, traced_by=traced_by)
    set_trace(new_node, trace)


def _trace_structurally(node: ast.AST, previous_parents: ParentSnapshot, traced_by: str) -> None:
    # Traverses the tree bottom-up, such that rebuilt children are traced before their parents.
    for child in ast.iter_child_nodes(node):
        _trace_structurally(child, previous_parents, traced_by)
    if not is_traceable(node) or get_trace(node) is not None:
        return
    origin = _find_structural_origin(node, previous_parents)
    if origin is None:
        return
    trace = NodeTrace(origin=origin, derivation=TraceDerivation.STRUCTURAL, traced_by=traced_by)
    set_trace(node, trace)


def _find_structural_origin(node: ast.AST, previous_parents: ParentSnapshot) -> NodeOrigin | None:
    node_type = type(node)
    for child in ast.iter_child_nodes(node):
        # Untraceable nodes are skipped, as they can be shared between many parents (e.g., `ast.Load`).
        if not is_traceable(child):
            continue
        previous_parent = previous_parents.get_parent(child)
        previous_parent_trace = get_trace(previous_parent) if previous_parent is not None else None
        if (
            previous_parent_trace is not None
            and previous_parent_trace.corresponds_to_origin
            and _types_correspond(node_type, type(previous_parent).__name__)
        ):
            previous_parent_origin = previous_parent_trace.origin
            return previous_parent_origin
        child_trace = get_trace(child)
        if child_trace is None or not child_trace.corresponds_to_origin:
            continue
        original_parent = child_trace.origin.parent
        if original_parent is not None and _types_correspond(node_type, original_parent.node_type):
            return original_parent
    # None of the children reveal which original node this node corresponds to.
    return None


def _types_correspond(node_type: type, other_node_type_name: str) -> bool:
    if node_type.__name__ == other_node_type_name:
        return True  # Nodes of the same type play the same role.
    other_node_type = getattr(ast, other_node_type_name, None)
    both_statements = (
        issubclass(node_type, ast.stmt) and isinstance(other_node_type, type) and issubclass(other_node_type, ast.stmt)
    )
    return both_statements


def _trace_contextually(node: ast.AST, context: NodeOrigin | None, traced_by: str) -> None:
    # Traverses the tree top-down, such that untraced nodes inherit the origin of their nearest traced ancestor.
    trace = get_trace(node)
    if trace is None and context is not None and is_traceable(node):
        trace = NodeTrace(origin=context, derivation=TraceDerivation.CONTEXT, traced_by=traced_by)
        set_trace(node, trace)
    child_context = trace.origin if trace is not None else context
    for child in ast.iter_child_nodes(node):
        _trace_contextually(child, child_context, traced_by)
