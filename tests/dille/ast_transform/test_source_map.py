"""
Specifies the source map that relates positions in the transformed source code
to positions in the original (untransformed) source code.
"""

import ast
import pickle
from collections import OrderedDict
from pathlib import Path

import astor
import astroid
import astroid.nodes as nodes
import pytest

from dille.ast_transformation.origin import SourceSpan, get_trace, set_trace
from dille.ast_transformation.source_map import SourceMap, build_source_map, find_original_span, get_source_map_path
from dille.ast_transformation.steps.identity_tracer import IdentityTracer
from dille.util.dille_file_names import dille_file_name

TRANSFORMED_CALL_SPAN = SourceSpan(lineno=2, col_offset=4, end_lineno=2, end_col_offset=8)
ORIGINAL_CALL_SPAN = SourceSpan(lineno=1, col_offset=4, end_lineno=1, end_col_offset=8)


def _parse_and_trace(source: str) -> ast.Module:
    tree = ast.parse(source)
    traced_tree = IdentityTracer().visit(tree)
    return traced_tree


class TestSourceSpan:
    def test_returns_span_of_ast_node(self) -> None:
        call = ast.parse("x = f(1)\n").body[0].value

        span = SourceSpan.of(call)

        assert span == ORIGINAL_CALL_SPAN

    def test_returns_span_of_astroid_node(self) -> None:
        call = next(astroid.parse("x = f(1)\n").nodes_of_class(nodes.Call))

        span = SourceSpan.of(call)

        assert span == ORIGINAL_CALL_SPAN

    def test_returns_none_for_unpositioned_node(self) -> None:
        span = SourceSpan.of(ast.parse("x = 1\n"))

        assert span is None


class TestSourceMap:
    def test_returns_original_span_of_mapped_span(self) -> None:
        source_map = SourceMap({TRANSFORMED_CALL_SPAN: ORIGINAL_CALL_SPAN})

        original_span = source_map.get(TRANSFORMED_CALL_SPAN)

        assert original_span == ORIGINAL_CALL_SPAN

    def test_returns_none_for_unmapped_span(self) -> None:
        source_map = SourceMap({TRANSFORMED_CALL_SPAN: ORIGINAL_CALL_SPAN})

        original_span = source_map.get(ORIGINAL_CALL_SPAN)

        assert original_span is None

    def test_round_trips_through_a_file(self, tmp_path: Path) -> None:
        source_map = SourceMap({TRANSFORMED_CALL_SPAN: ORIGINAL_CALL_SPAN, ORIGINAL_CALL_SPAN: ORIGINAL_CALL_SPAN})
        path = tmp_path.joinpath("map.json")

        source_map.save(path)
        loaded = SourceMap.load(path)

        assert dict(loaded.items()) == dict(source_map.items())

    def test_refuses_to_load_file_that_references_other_classes(self, tmp_path: Path) -> None:
        # Source maps are looked up next to analyzed files, so loading one must not be able to execute code.
        path = tmp_path.joinpath("map.pkl")
        malicious = dict(format_version=1, spans=OrderedDict())
        path.write_bytes(pickle.dumps(malicious))

        with pytest.raises(pickle.UnpicklingError):
            SourceMap.load(path)

    def test_places_source_map_next_to_the_transformed_file(self, tmp_path: Path) -> None:
        transformed_path = tmp_path.joinpath("script.py")

        source_map_path = get_source_map_path(transformed_path)

        assert source_map_path.parent == tmp_path
        assert source_map_path != transformed_path
        assert source_map_path.name == dille_file_name("source_map_script.pickle")


class TestBuildSourceMap:
    def test_maps_reparsed_positions_of_shifted_nodes_to_their_origins(self) -> None:
        tree = _parse_and_trace("x = f(1)\n")
        # Inserts a new (untraced) statement, shifting the original statement down one line.
        tree.body.insert(0, ast.Assign(targets=[ast.Name(id="y", ctx=ast.Store())], value=ast.Constant(value=0)))
        tree = ast.fix_missing_locations(tree)
        transformed_code = astor.to_source(tree)
        assert transformed_code == "y = 0\nx = f(1)\n"

        source_map = build_source_map(tree, transformed_code)

        assert source_map.get(TRANSFORMED_CALL_SPAN) == ORIGINAL_CALL_SPAN
        # The new statement has no origin, so it isn't mapped.
        assert source_map.get(SourceSpan(lineno=1, col_offset=0, end_lineno=1, end_col_offset=5)) is None

    def test_maps_expanded_attribute_chain_to_the_origin_of_the_dotted_name(self) -> None:
        # `ImportExpander` replaces aliases with a dotted `ast.Name`, which is parsed back as an `ast.Attribute` chain.
        tree = _parse_and_trace("rf = RF()\n")
        call = tree.body[0].value
        dotted_name = ast.Name(id="sklearn.ensemble.RandomForestClassifier", ctx=ast.Load())
        set_trace(dotted_name, get_trace(call.func))
        call.func = dotted_name
        transformed_code = astor.to_source(tree)
        assert transformed_code == "rf = sklearn.ensemble.RandomForestClassifier()\n"

        source_map = build_source_map(tree, transformed_code)

        alias_span = SourceSpan(lineno=1, col_offset=5, end_lineno=1, end_col_offset=7)
        expanded_call_span = SourceSpan(lineno=1, col_offset=5, end_lineno=1, end_col_offset=46)
        expanded_attribute_span = SourceSpan(lineno=1, col_offset=5, end_lineno=1, end_col_offset=44)
        sklearn_name_span = SourceSpan(lineno=1, col_offset=5, end_lineno=1, end_col_offset=12)
        assert source_map.get(expanded_call_span) == SourceSpan(lineno=1, col_offset=5, end_lineno=1, end_col_offset=9)
        assert source_map.get(expanded_attribute_span) == alias_span
        assert source_map.get(sklearn_name_span) == alias_span

    def test_raises_exception_for_transformed_code_that_is_not_valid_python(self) -> None:
        # Some transformations produce invalid code (which pylint reports as a syntax error), so this must not fail.
        tree = _parse_and_trace("x = f(1)\n")

        with pytest.raises(SyntaxError):
            build_source_map(tree, "x = \n")


class TestFindOriginalSpan:
    def test_finds_no_original_span_for_module_without_source_map(self) -> None:
        call = next(astroid.parse("y = 0\nx = f(1)\n").nodes_of_class(nodes.Call))

        original_span = find_original_span(call)

        assert original_span is None

    def test_finds_no_original_span_for_unmapped_node(self, tmp_path: Path) -> None:
        transformed_path = tmp_path.joinpath("script.py")
        transformed_code = "y = 0\nx = f(1)\n"
        transformed_path.write_text(transformed_code, encoding="utf-8")
        SourceMap().save(get_source_map_path(transformed_path))
        call = next(astroid.parse(transformed_code, path=str(transformed_path)).nodes_of_class(nodes.Call))

        original_span = find_original_span(call)

        assert original_span is None

    def test_finds_no_original_span_when_source_map_cannot_be_loaded(self, tmp_path: Path) -> None:
        transformed_path = tmp_path.joinpath("script.py")
        transformed_code = "y = 0\nx = f(1)\n"
        transformed_path.write_text(transformed_code, encoding="utf-8")
        get_source_map_path(transformed_path).write_bytes(b"not a source map")
        call = next(astroid.parse(transformed_code, path=str(transformed_path)).nodes_of_class(nodes.Call))

        original_span = find_original_span(call)

        assert original_span is None

    def test_finds_original_span_through_source_map_next_to_the_analyzed_file(self, tmp_path: Path) -> None:
        transformed_path = tmp_path.joinpath("script.py")
        transformed_code = "y = 0\nx = f(1)\n"
        transformed_path.write_text(transformed_code, encoding="utf-8")
        SourceMap({TRANSFORMED_CALL_SPAN: ORIGINAL_CALL_SPAN}).save(get_source_map_path(transformed_path))
        call = next(astroid.parse(transformed_code, path=str(transformed_path)).nodes_of_class(nodes.Call))

        original_span = find_original_span(call)

        assert original_span == ORIGINAL_CALL_SPAN
