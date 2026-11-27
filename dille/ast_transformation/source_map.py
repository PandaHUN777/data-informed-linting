"""
Source maps relate the positions of nodes in the transformed source code to the positions of their origins
in the original source code. A source map is built after the AST transformations by parsing the
transformed code again and aligning it with the traced, transformed tree. This way, the positions in the
source map are the exact positions that `ast` and `astroid` assign when parsing the transformed code. The
source map is stored next to the transformed file, so the analysis can report findings in terms of the
original source code.
"""

import ast
import logging
import pickle
from collections.abc import ItemsView, Mapping
from pathlib import Path
from typing import Any, Optional
from weakref import WeakKeyDictionary

import astroid.nodes as nodes

from dille.ast_transformation.origin import NodeOrigin, SourceSpan, get_trace
from dille.util.dille_file_names import dille_file_name

logger = logging.getLogger(__name__)

_SOURCE_MAP_FORMAT_VERSION = 1

# Caches the source maps of analyzed modules; entries are removed when astroid releases the module.
_MODULE_SOURCE_MAPS: "WeakKeyDictionary[nodes.Module, SourceMap | None]" = WeakKeyDictionary()


class SourceMap:
    """Maps spans in the transformed source code to the spans of their origins in the original source code."""

    def __init__(self, entries: Optional[Mapping[SourceSpan, SourceSpan]] = None) -> None:
        self._entries: dict[SourceSpan, SourceSpan] = dict()
        if entries is not None:
            self._entries.update(entries)

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, transformed_span: SourceSpan, original_span: SourceSpan) -> None:
        self._entries[transformed_span] = original_span

    def get(self, transformed_span: Optional[SourceSpan]) -> Optional[SourceSpan]:
        """Returns the original span of the transformed span, or `None` if it is not mapped."""
        if transformed_span is None:
            # Nodes without a position cannot be mapped.
            return None
        original_span = self._entries.get(transformed_span)
        return original_span

    def items(self) -> ItemsView[SourceSpan, SourceSpan]:
        return self._entries.items()

    def save(self, path: Path) -> None:
        serialized = dict(format_version=_SOURCE_MAP_FORMAT_VERSION, spans=self._entries)
        with open(path, "wb") as output_file:
            pickle.dump(serialized, output_file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "SourceMap":
        with open(path, "rb") as input_file:
            serialized = _SourceMapUnpickler(input_file).load()
        if not isinstance(serialized, dict) or serialized.get("format_version") != _SOURCE_MAP_FORMAT_VERSION:
            raise ValueError(f"'{path}' is not a source map of format version {_SOURCE_MAP_FORMAT_VERSION}.")
        source_map = cls(serialized["spans"])
        return source_map


class _SourceMapUnpickler(pickle.Unpickler):
    """
    Unpickler that can only load the classes that source maps consist of. Source maps are looked up next to the
    analyzed files (e.g., in a repository that is analyzed in plugin mode), so loading a file that happens to be
    there must never execute arbitrary code, which unrestricted unpickling allows.
    """

    def find_class(self, module: str, name: str) -> Any:
        if module != SourceSpan.__module__ or name != SourceSpan.__qualname__:
            raise pickle.UnpicklingError(f"Source maps cannot contain `{module}.{name}`.")
        source_span_type = SourceSpan
        return source_span_type


def get_source_map_path(transformed_path: Path) -> Path:
    """Returns the path of the source map that belongs to the transformed file."""
    source_map_name = dille_file_name(f"source_map_{transformed_path.stem}.pickle")
    source_map_path = transformed_path.with_name(source_map_name)
    return source_map_path


def build_source_map(transformed_tree: ast.AST, transformed_code: str) -> SourceMap:
    """
    Builds the source map of the transformed code, which must be generated from the (traced) transformed tree.
    The transformed code is parsed again, which yields the positions the analysis observes, and the resulting
    tree is aligned with the transformed tree, such that the positions can be related to the nodes' origins.
    """
    source_map = SourceMap()
    # NOTE: When any transformer introduces a syntax error,
    # this is the line that will probably fail.
    reparsed_tree = ast.parse(transformed_code)
    _align(transformed_tree, reparsed_tree, source_map)
    return source_map


def find_original_span(node: nodes.NodeNG) -> Optional[SourceSpan]:
    """
    Returns the span of the node's origin in the original source code. It uses the source map that is stored
    next to the analyzed (i.e., transformed) file. Returns `None` if there is no such source map (e.g., when
    the analyzed code was not transformed), or if the node is not in it.
    """
    source_map = _get_module_source_map(node.root())
    if source_map is None:
        # The analyzed module cannot be traced back to an original source.
        return None
    original_span = source_map.get(SourceSpan.of(node))
    return original_span


def _align(transformed_node: ast.AST, reparsed_node: ast.AST, source_map: SourceMap) -> None:
    trace = get_trace(transformed_node)
    if type(transformed_node) is not type(reparsed_node):
        # The trees diverge where the transformed tree contains a node that is generated as code with a different
        # structure; e.g., `ImportExpander` creates `ast.Name`s with dotted names, which are parsed as `ast.Attribute`
        # chains. The reparsed subtree is the code generated for the transformed node, so it shares the node's origin.
        if trace is not None:
            for reparsed_descendant in ast.walk(reparsed_node):
                _add_to_source_map(source_map, reparsed_descendant, trace.origin)
        return
    if trace is not None:
        _add_to_source_map(source_map, reparsed_node, trace.origin)
    for field in transformed_node._fields:
        transformed_value = getattr(transformed_node, field, None)
        reparsed_value = getattr(reparsed_node, field, None)
        if isinstance(transformed_value, ast.AST) and isinstance(reparsed_value, ast.AST):
            _align(transformed_value, reparsed_value, source_map)
        elif isinstance(transformed_value, list) and isinstance(reparsed_value, list):
            _align_lists(transformed_node, field, transformed_value, reparsed_value, source_map)


def _align_lists(
    transformed_node: ast.AST,
    field: str,
    transformed_values: list[Any],
    reparsed_values: list[Any],
    source_map: SourceMap,
) -> None:
    if len(transformed_values) != len(reparsed_values):
        logger.debug(
            f"Cannot align `{type(transformed_node).__name__}.{field}`, as the trees have a different number of elements."
        )
        return
    for transformed_value, reparsed_value in zip(transformed_values, reparsed_values):
        if isinstance(transformed_value, ast.AST) and isinstance(reparsed_value, ast.AST):
            _align(transformed_value, reparsed_value, source_map)


def _add_to_source_map(source_map: SourceMap, reparsed_node: ast.AST, origin: NodeOrigin) -> None:
    transformed_span = SourceSpan.of(reparsed_node)
    if transformed_span is None:
        return
    # Nested nodes can share a span (e.g., an expression statement and its call). Nodes are added top-down,
    # so the innermost node, whose origin is the most specific, takes precedence.
    source_map.add(transformed_span, origin.span)


def _get_module_source_map(module: nodes.Module) -> SourceMap | None:
    if module in _MODULE_SOURCE_MAPS:
        return _MODULE_SOURCE_MAPS[module]
    source_map = _load_module_source_map(module)
    _MODULE_SOURCE_MAPS[module] = source_map
    return source_map


def _load_module_source_map(module: nodes.Module) -> SourceMap | None:
    if module.file is None:
        # The module was not parsed from a file (e.g., `astroid.parse` without a path).
        return None
    source_map_path = get_source_map_path(Path(module.file))
    if not source_map_path.exists():
        # The analyzed file was not produced by the AST transformations.
        return None
    try:
        source_map = SourceMap.load(source_map_path)
    except Exception as ex:
        # Unpickling corrupt (or refused) files can raise a variety of exceptions; we then report analyzed locations.
        logger.warning(f"Ignoring source map '{source_map_path}', as it cannot be loaded: {ex}")
        return None
    return source_map
