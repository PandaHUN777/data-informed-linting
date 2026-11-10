"""
Data structures that describe the origin of AST nodes during the (old) AST transformations; i.e., the
node in the original (untransformed) source code that a node in the transformed tree stems from.
"""

import ast
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import astroid.nodes as nodes

_TRACE_KEY = "_dille_trace"

_SPAN_ATTRIBUTES = ("lineno", "col_offset", "end_lineno", "end_col_offset")


@dataclass(frozen=True)
class SourceSpan:
    """
    The position of a node in source code. This follows the conventions of `ast` (and `astroid`):
    lines are 1-based, and column offsets are 0-based UTF-8 byte offsets.
    """

    lineno: int | None
    col_offset: int | None
    end_lineno: int | None
    end_col_offset: int | None

    @classmethod
    def of(cls, node: ast.AST | nodes.NodeNG) -> Optional["SourceSpan"]:
        """Returns the span of an `ast` or `astroid` node, or `None` if the node has no (complete) position."""
        positions = [getattr(node, attribute, None) for attribute in _SPAN_ATTRIBUTES]
        if any(position is None for position in positions):
            # Some nodes, like modules and `ast.arguments`, have no position.
            return None
        span = cls(*positions)
        return span


@dataclass(frozen=True)
class NodeOrigin:
    """A node in the original (untransformed) source code."""

    node_type: str
    span: SourceSpan
    # The origin of the node's parent in the original tree; `None` if the parent has no position (e.g., a module).
    parent: Optional["NodeOrigin"]

    def __deepcopy__(self, memo: dict) -> "NodeOrigin":
        # Origins are immutable, so copies of a node can share them.
        return self


class TraceDerivation(Enum):
    """Describes how the origin of a node was derived."""

    # The node is the original node, or a copy of it.
    IDENTITY = "identity"
    # The node was rebuilt during a transformation, and structurally corresponds to the original node.
    STRUCTURAL = "structural"
    # The node was introduced during a transformation while transforming the original node.
    CONTEXT = "context"


@dataclass(frozen=True)
class NodeTrace:
    """Ties a node in the transformed tree to its origin."""

    origin: NodeOrigin
    derivation: TraceDerivation
    # The name of the tracer or transformer that assigned the origin, for debugging purposes.
    traced_by: str

    @property
    def is_exact(self) -> bool:
        """Whether the node is its origin, or a copy of it."""
        is_exact = self.derivation == TraceDerivation.IDENTITY
        return is_exact

    @property
    def corresponds_to_origin(self) -> bool:
        """Whether the node represents its origin, rather than merely being introduced while transforming it."""
        corresponds = self.derivation != TraceDerivation.CONTEXT
        return corresponds

    def __deepcopy__(self, memo: dict) -> "NodeTrace":
        # Traces are immutable, so copies of a node can share them.
        return self


def is_traceable(node: ast.AST) -> bool:
    """
    Whether nodes of this type have a position in source code (e.g., statements and expressions).
    Other nodes are not traced; e.g., `ast.parse` shares one `ast.Load` instance between all nodes.
    """
    traceable = "lineno" in type(node)._attributes
    return traceable


def get_trace(node: ast.AST) -> Optional[NodeTrace]:
    trace = getattr(node, _TRACE_KEY, None)
    return trace


def set_trace(node: ast.AST, trace: NodeTrace) -> None:
    setattr(node, _TRACE_KEY, trace)
