"""
PipelineExtracterv2
====================

Walks an astroid AST and builds a graph of `PipelineNode` objects that traces
how data flows through a script: assignments, calls, attribute access,
subscripting, binary/unary/boolean operations, comparisons, containers,
f-strings, the walrus operator, etc.

Design notes
------------
* `_extract_for` is the single choke point every AST node passes through.
  It caches results by `ast_node` identity (so a value used by two
  different pipeline steps becomes one shared `PipelineNode` with two
  children, not two separate nodes), guards against cyclical data flow,
  short-circuits constants, and converts a missing/failing command into a
  `BrokenPipelineNode` instead of letting the whole extraction crash.
* Terminal nodes: a `Const`, or a `List`/`Tuple`/`Set`/`Dict` built
  entirely out of constants, is treated as a terminal (root) node - we
  don't dive into its elements. This is handled once, centrally, in
  `_extract_for` via `_is_constant_expression`, rather than in each
  container's visitor.
* Every other "value producing" node (`Attribute`, `Subscript`, `BinOp`,
  mixed-content containers, ...) is represented with a plain
  `PipelineNode`. Only `Call` nodes get the richer `PipelineCallNode`
  (they're the only ones that carry `kwargs` / `keyword_to_parent_mapping`
  / `imported_name`).
* `PipelineNode` is a `@dataclass(eq=True)`, so its generated `__eq__`
  recurses into `parents`/`children`. De-duping candidate parents with
  `==` would therefore be slow (and risks recursing through the whole
  graph), so `_as_parent_list` de-dupes by `id()` instead.
* Out of scope (per spec): loops, if-statements, `Keyword`, and `Starred`
  are not handled. If one of those (or anything else without a
  `_extract_trace_for_*` handler) is encountered, it becomes a
  `BrokenPipelineNode` rather than raising.

Collaborator interfaces used
-----------------------------
* `AstroidCommandHelper.safe_invoke_command(node, **kwargs) -> tuple[bool, TReturn | None]`
  - `(True, result)` if a `_extract_trace_for_<type>` handler exists and
    ran, `(False, None)` (or a raised exception, also handled) otherwise.
* `CallNameResolver.resolve(call: nodes.Call) -> str | None`.
* `EnrichedKwargs`:
  - `.keywords() -> Sequence[str]`
  - `.has(key: str) -> bool`
  - `.get(key: str) -> nodes.NodeNG` (raises if the value isn't a NodeNG,
    e.g. a plain literal default filled in for an argument the caller
    didn't supply - in that case there's no AST node to trace, so we skip
    it rather than calling `.get_const`).

TODO: fix the two import blocks below to point at your actual modules.
"""

from __future__ import annotations

from astroid import nodes
import logging

import astroid.nodes as nodes

from dille.dastroid.node_timestamp import get_root_timestamp
from dille.dastroid.astroid_command_helper import AstroidCommandHelper
from dille.dastroid.call_name_resolver import CallNameResolver
from dille.dastroid.kwargs.enriched_kwargs import (
    build_enriched_kwargs_from_call,
    build_enriched_kwargs_from_subscript,
)
from dille.dastroid.node_to_string import node_to_string
from dille.tracing.data_tracer import DataTracer
from dille.extract_pipeline.pipeline_extracter import PipelineNode, BrokenPipelineNode, PipelineCallNode

logger = logging.getLogger(__name__)


class PipelineExtracterv2(AstroidCommandHelper[PipelineNode]):
    def __init__(self, data_tracer: DataTracer):
        super().__init__(invoker=self, command_prefix="_extract_trace_for_")
        self._data_tracer = data_tracer
        self._name_resolver = CallNameResolver(data_tracer)
        self._node_cache: dict[nodes.NodeNG, PipelineNode] = dict()
        self._in_progress: set[nodes.NodeNG] = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, node: nodes.NodeNG) -> list[PipelineNode]:
        """Extract the pipeline graph rooted under `node`.

        Returns one `PipelineNode` per top-level pipeline step - i.e. per
        `Call` whose value is directly assigned to something
        (`x = some_call(...)` / `x: T = some_call(...)`). Nested calls used
        as arguments are still fully traced; they just show up as parents
        of the relevant root node(s) rather than as entries in this list.

        Use `get_all_extracted_nodes()` afterwards if you want every node
        created during the walk (including intermediate/nested ones)
        flattened into a single list.
        """
        self._node_cache = dict()
        self._in_progress = set()

        pipeline_nodes: list[PipelineNode] = list()
        for call_node in node.nodes_of_class(nodes.Call):
            if not isinstance(call_node.parent, (nodes.Assign, nodes.AnnAssign)):
                continue
            pipeline_nodes.append(self._extract_for(call_node))
        return pipeline_nodes

    def get_all_extracted_nodes(self) -> list[PipelineNode]:
        """Every `PipelineNode` built during the most recent `extract()` call."""
        return list(self._node_cache.values())

    # ------------------------------------------------------------------
    # Dispatch / error handling
    # ------------------------------------------------------------------

    def _extract_for(self, node: nodes.NodeNG, **kwargs) -> PipelineNode:
        if node is None:
            return BrokenPipelineNode(
                reason="Encountered a `None` AST node while tracing data flow."
            )

        cached = self._node_cache.get(node)
        if cached is not None:
            return cached

        if node in self._in_progress:
            pipeline_node = BrokenPipelineNode(
                reason=f"Cyclical data flow detected while tracing {node_to_string(node)!r}."
            )
            self._node_cache[node] = pipeline_node
            return pipeline_node

        if self._is_constant_expression(node):
            # Constants (and lists/tuples/sets/dicts made entirely of
            # constants) are terminal - never dispatched, never dived into.
            pipeline_node = PipelineNode(ast_node=node, is_root_node=True, parents=list(), children=None)
            self._node_cache[node] = pipeline_node
            return pipeline_node

        self._in_progress.add(node)
        try:
            succeeded, pipeline_node = self.safe_invoke_command(node, **kwargs)
            if not succeeded or pipeline_node is None:
                pipeline_node = BrokenPipelineNode(
                    reason=(
                        f"No extraction command registered for "
                        f"{type(node).__name__} ({node_to_string(node)!r})."
                    )
                )
        except Exception as exc:  # noqa: BLE001 - deliberately broad: any
            # failure (a DataTracer error, a malformed node, ...) should
            # degrade to a BrokenPipelineNode rather than abort extraction.
            pipeline_node = BrokenPipelineNode(
                reason=(
                    f"Failed to extract a pipeline node for "
                    f"{node_to_string(node)!r} ({type(node).__name__}): {exc}"
                )
            )
        finally:
            self._in_progress.discard(node)

        self._node_cache[node] = pipeline_node
        return pipeline_node

    # ------------------------------------------------------------------
    # Small shared helpers
    # ------------------------------------------------------------------

    def _is_constant_expression(self, node: nodes.NodeNG) -> bool:
        """A `Const`, or a `List`/`Tuple`/`Set`/`Dict` built entirely out of
        constants (recursively). These are treated as terminal/root nodes.
        """
        if isinstance(node, nodes.Const):
            return True
        if isinstance(node, (nodes.List, nodes.Tuple, nodes.Set)):
            return all(self._is_constant_expression(element) for element in node.elts)
        if isinstance(node, nodes.Dict):
            return all(
                (key is None or self._is_constant_expression(key)) and self._is_constant_expression(value)
                for key, value in node.items
            )
        return False

    def _as_parent_list(self, *candidate_parents: PipelineNode | None) -> list[PipelineNode]:
        """De-duplicate candidate parents by identity, preserving order.

        We dedupe by `id()` rather than `==`: `PipelineNode`'s generated
        `__eq__` recurses into `parents`/`children`, which is both slow and
        beside the point here - we only care whether it's the same object.
        """
        parents: list[PipelineNode] = list()
        seen_ids: set[int] = set()
        for candidate in candidate_parents:
            if candidate is None:
                continue
            if id(candidate) in seen_ids:
                continue
            seen_ids.add(id(candidate))
            parents.append(candidate)
        return parents

    def _link_children(self, pipeline_node: PipelineNode, parents: list[PipelineNode]) -> None:
        for parent in parents:
            parent.add_child(pipeline_node)

    def _make_node(self, ast_node: nodes.NodeNG, parents: list[PipelineNode]) -> PipelineNode:
        """Build a plain (non-call) `PipelineNode`, wiring up parent/child links.

        `is_root_node` is derived from whether any parents were found - a
        node with no traceable inputs is, by definition, a root.
        """
        pipeline_node = PipelineNode(
            ast_node=ast_node,
            is_root_node=len(parents) == 0,
            parents=parents,
            children=None,
        )
        self._link_children(pipeline_node, parents)
        return pipeline_node

    # ------------------------------------------------------------------
    # Calls
    # ------------------------------------------------------------------

    def _extract_trace_for_call(self, node: nodes.Call) -> PipelineNode:
        enriched_kwargs = build_enriched_kwargs_from_call(node, self._data_tracer)

        keyword_to_parent_mapping: dict[str, PipelineNode] = dict()
        candidate_parents: list[PipelineNode] = list()
        for keyword in enriched_kwargs.keywords():
            try:
                value_node = enriched_kwargs.get(keyword)
            except Exception:
                # Not a NodeNG - e.g. a plain literal default value filled
                # in for an argument the caller didn't supply. There's no
                # AST node to trace, so it contributes no parent.
                continue
            parent_node = self._extract_for(value_node)
            keyword_to_parent_mapping[keyword] = parent_node
            candidate_parents.append(parent_node)

        parents = self._as_parent_list(*candidate_parents)
        imported_name = self._name_resolver.resolve(node)

        pipeline_node = PipelineCallNode(
            ast_node=node,
            is_root_node=False,
            parents=parents,
            children=None,
            kwargs=enriched_kwargs,
            keyword_to_parent_mapping=keyword_to_parent_mapping,
            imported_name=imported_name,
        )
        self._link_children(pipeline_node, parents)
        return pipeline_node

    # ------------------------------------------------------------------
    # Attribute / Subscript access
    # ------------------------------------------------------------------

    def _extract_trace_for_attribute(self, node: nodes.Attribute) -> PipelineNode:
        parent_node = self._extract_for(node.expr)
        return self._make_node(node, self._as_parent_list(parent_node))

    def _extract_trace_for_subscript(self, node: nodes.Subscript) -> PipelineNode:
        enriched_kwargs = build_enriched_kwargs_from_subscript(node, self._data_tracer)

        candidate_parents: list[PipelineNode] = list()
        for keyword in ("self", "slice"):
            if not enriched_kwargs.has(keyword):
                continue
            try:
                value_node = enriched_kwargs.get(keyword)
            except Exception:
                continue
            candidate_parents.append(self._extract_for(value_node))

        parents = self._as_parent_list(*candidate_parents)
        pipeline_node = PipelineCallNode(
            ast_node=node,
            is_root_node=False,
            parents=parents,
            children=None,
            kwargs=enriched_kwargs,
            keyword_to_parent_mapping={'self': parents[0], 'slice': parents[1]},
            imported_name=None,
        )
        return pipeline_node

    # ------------------------------------------------------------------
    # Names / walrus
    # ------------------------------------------------------------------

    def _extract_trace_for_name(self, node: nodes.Name) -> PipelineNode:
        return self._resolve_name_like(node)

    def _extract_trace_for_assignname(self, node: nodes.AssignName) -> PipelineNode:
        # `build_enriched_kwargs_from_call`/`_subscript` resolve `Name`
        # arguments down to their canonical `AssignName` node *before* we
        # ever see them, so this handler is hit constantly - almost every
        # plain-variable call argument arrives as an AssignName, not a
        # Name. Without it, all of those collapsed to BrokenPipelineNode.
        return self._resolve_name_like(node)

    def _resolve_name_like(self, node: nodes.Name | nodes.AssignName) -> PipelineNode:
        assigned_value_node = self._data_tracer.resolve_to_assigned_value_node(node)

        if assigned_value_node is None:
            # No traceable assignment (e.g. a parameter, an import, a
            # for-loop/with-statement target, or something assigned outside
            # the traced scope) - this name is a root input to the pipeline.
            canonical_name_node = self._data_tracer.resolve_to_canonical_name_node(node)
            return PipelineNode(
                ast_node=canonical_name_node if canonical_name_node is not None else node,
                is_root_node=True,
                parents=list(),
                children=None,
            )

        # Recurse into whatever produced this name's value (a Call,
        # Subscript, BinOp, ...); `_extract_for` handles caching/cycles.
        return self._extract_for(assigned_value_node)

    def _extract_trace_for_namedexpr(self, node: nodes.NamedExpr) -> PipelineNode:
        # Walrus assignment `(x := value)` - the produced value is the RHS.
        return self._extract_for(node.value)

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------

    def _extract_trace_for_binop(self, node: nodes.BinOp) -> PipelineNode:
        left_parent = self._extract_for(node.left)
        right_parent = self._extract_for(node.right)
        return self._make_node(node, self._as_parent_list(left_parent, right_parent))

    def _extract_trace_for_boolop(self, node: nodes.BoolOp) -> PipelineNode:
        operand_parents = [self._extract_for(value) for value in node.values]
        return self._make_node(node, self._as_parent_list(*operand_parents))

    def _extract_trace_for_unaryop(self, node: nodes.UnaryOp) -> PipelineNode:
        operand_parent = self._extract_for(node.operand)
        return self._make_node(node, self._as_parent_list(operand_parent))

    def _extract_trace_for_compare(self, node: nodes.Compare) -> PipelineNode:
        operand_parents = [self._extract_for(node.left)]
        for _op, comparator in node.ops:
            operand_parents.append(self._extract_for(comparator))
        return self._make_node(node, self._as_parent_list(*operand_parents))

    def _extract_trace_for_ifexp(self, node: nodes.IfExp) -> PipelineNode:
        body_parent = self._extract_for(node.body)
        orelse_parent = self._extract_for(node.orelse)
        test_parent = self._extract_for(node.test)
        return self._make_node(node, self._as_parent_list(body_parent, orelse_parent, test_parent))

    # ------------------------------------------------------------------
    # Containers
    #
    # Note: containers made entirely of constants never reach these
    # handlers - `_extract_for` treats them as terminal up front (see
    # `_is_constant_expression`). These only run for *mixed* content
    # (at least one non-constant element).
    # ------------------------------------------------------------------

    def _extract_trace_for_list(self, node: nodes.List) -> PipelineNode:
        return self._extract_trace_for_sequence(node)

    def _extract_trace_for_tuple(self, node: nodes.Tuple) -> PipelineNode:
        return self._extract_trace_for_sequence(node)

    def _extract_trace_for_set(self, node: nodes.Set) -> PipelineNode:
        return self._extract_trace_for_sequence(node)

    def _extract_trace_for_sequence(self, node: nodes.NodeNG) -> PipelineNode:
        element_parents = [self._extract_for(element) for element in node.elts]
        return self._make_node(node, self._as_parent_list(*element_parents))

    def _extract_trace_for_dict(self, node: nodes.Dict) -> PipelineNode:
        item_parents: list[PipelineNode] = list()
        for key_node, value_node in node.items:
            if key_node is not None:
                item_parents.append(self._extract_for(key_node))
            item_parents.append(self._extract_for(value_node))
        return self._make_node(node, self._as_parent_list(*item_parents))

    def _extract_trace_for_slice(self, node: nodes.Slice) -> PipelineNode:
        components = [component for component in (node.lower, node.upper, node.step) if component is not None]
        component_parents = [self._extract_for(component) for component in components]
        return self._make_node(node, self._as_parent_list(*component_parents))

    # ------------------------------------------------------------------
    # Strings / f-strings
    # ------------------------------------------------------------------

    def _extract_trace_for_joinedstr(self, node: nodes.JoinedStr) -> PipelineNode:
        value_parents = [self._extract_for(value) for value in node.values]
        return self._make_node(node, self._as_parent_list(*value_parents))

    def _extract_trace_for_formattedvalue(self, node: nodes.FormattedValue) -> PipelineNode:
        return self._extract_for(node.value)

    # ------------------------------------------------------------------
    # Leaves
    # ------------------------------------------------------------------

    def _extract_trace_for_lambda(self, node: nodes.Lambda) -> PipelineNode:
        # A lambda introduces its own mini-scope; we treat it as an opaque
        # root-level callable value rather than tracing into its body.
        return PipelineNode(ast_node=node, is_root_node=True, parents=list(), children=None)

    # `Const` never reaches a handler - it's caught by the
    # `_is_constant_expression` short-circuit in `_extract_for`.
    #
    # `Keyword`, `Starred`, and anything statement-level (loops, `if`s,
    # ...) have no handler by design; per spec they aren't supported, and
    # `_extract_for` will surface them as a `BrokenPipelineNode` rather
    # than raising.
