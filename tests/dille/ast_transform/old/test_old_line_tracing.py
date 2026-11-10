"""
Specifies line traceability through the complete (old) AST transformation pipeline: calls in the
transformed code, as parsed by astroid during analysis, must map to their call in the original code.
"""

import ast
from pathlib import Path
from textwrap import dedent

import astroid
from astroid import nodes

from dille.ast_transformation.old.origin import SourceSpan
from dille.ast_transformation.old.source_map import SourceMap
from dille.ast_transformation.old.transform import preprocess_pycode

RESOURCE_SCRIPTS_DIR = Path(__file__).parents[3].joinpath("resources", "scripts")


def _transform(source: str, directory: Path) -> tuple[nodes.Module, SourceMap]:
    transformed_code, source_map = preprocess_pycode(source, directory)
    assert isinstance(source_map, SourceMap)
    # Parses the code the same way the analysis does, so the positions are the analyzed ones.
    transformed_module = astroid.parse(transformed_code)
    return transformed_module, source_map


def _original_span(source: str, code: str, *, node_type: type[ast.AST] = ast.Call) -> SourceSpan:
    """Returns the span of the unique `node_type` node in the original source that unparses to `code`."""
    matches = [
        SourceSpan.of(node) for node in ast.walk(ast.parse(source))
        if isinstance(node, node_type) and ast.unparse(node) == code
    ]
    assert len(matches) == 1, f"Expected exactly one node matching {code!r}, found {len(matches)}."
    span = matches[0]
    assert span is not None, "Expected span to be not None."
    return span


def _called_name(call: nodes.Call) -> str | None:
    if isinstance(call.func, nodes.Attribute):
        return call.func.attrname
    if isinstance(call.func, nodes.Name):
        return call.func.name
    # Calls on arbitrary expressions have no name.
    return None


def _mapped_calls(module: nodes.Module, source_map: SourceMap, called_name: str) -> list[SourceSpan | None]:
    """Returns the original spans of all transformed calls to `called_name`, in order of appearance."""
    calls = [call for call in module.nodes_of_class(nodes.Call) if _called_name(call) == called_name]
    assert len(calls) > 0, f"The transformed code contains no calls to {called_name!r}:\n{module.as_string()}"
    original_spans = [source_map.get(SourceSpan.of(call)) for call in calls]
    return original_spans


class TestLineTracing:
    def test_maps_untransformed_call_to_itself(self, tmp_path: Path) -> None:
        source = "x = f(a)\n"

        module, source_map = _transform(source, tmp_path)

        assert _mapped_calls(module, source_map, "f") == [_original_span(source, "f(a)")]

    def test_maps_extracted_nested_calls_to_their_original_calls(self, tmp_path: Path) -> None:
        source = "y = f(g(1), k=h(2))\n"

        module, source_map = _transform(source, tmp_path)

        assert _mapped_calls(module, source_map, "f") == [_original_span(source, "f(g(1), k=h(2))")]
        assert _mapped_calls(module, source_map, "g") == [_original_span(source, "g(1)")]
        assert _mapped_calls(module, source_map, "h") == [_original_span(source, "h(2)")]

    def test_maps_extracted_call_of_multiline_statement_to_its_original_line(self, tmp_path: Path) -> None:
        source = dedent("""\
            import pandas as pd
            model.fit(X,
                      pd.Series(y))
            """)

        module, source_map = _transform(source, tmp_path)

        series_span = _original_span(source, "pd.Series(y)")
        assert series_span.lineno == 3
        assert _mapped_calls(module, source_map, "Series") == [series_span]
        assert _mapped_calls(module, source_map, "fit") == [_original_span(source, "model.fit(X, pd.Series(y))")]

    def test_maps_split_chain_calls_to_their_original_calls(self, tmp_path: Path) -> None:
        source = 'X = df.drop(columns=["y"]).values.astype(float)\n'

        module, source_map = _transform(source, tmp_path)

        assert _mapped_calls(module, source_map, "drop") == [_original_span(source, "df.drop(columns=['y'])")]
        assert _mapped_calls(module, source_map, "astype") == [
            _original_span(source, "df.drop(columns=['y']).values.astype(float)")
        ]

    def test_maps_call_with_expanded_alias_to_its_original_call(self, tmp_path: Path) -> None:
        source = dedent("""\
            from sklearn.ensemble import RandomForestClassifier as RF
            rf = RF(n_estimators=10)
            """)

        module, source_map = _transform(source, tmp_path)

        assert _mapped_calls(module, source_map, "RandomForestClassifier") == [_original_span(source, "RF(n_estimators=10)")]

    def test_maps_expanded_alias_to_its_original_name(self, tmp_path: Path) -> None:
        source = dedent("""\
            from sklearn.ensemble import RandomForestClassifier as RF
            rf = RF(n_estimators=10)
            """)

        module, source_map = _transform(source, tmp_path)

        expanded_names = [
            node
            for node in module.nodes_of_class(nodes.Attribute)
            if node.as_string() == "sklearn.ensemble.RandomForestClassifier"
        ]
        assert len(expanded_names) == 1
        alias_span = _original_span(source, "RF", node_type=ast.Name)
        assert source_map.get(SourceSpan.of(expanded_names[0])) == alias_span

    def test_maps_call_with_removed_inplace_argument_to_its_original_call(self, tmp_path: Path) -> None:
        source = "df.dropna(inplace=True)\n"

        module, source_map = _transform(source, tmp_path)

        assert _mapped_calls(module, source_map, "dropna") == [_original_span(source, "df.dropna(inplace=True)")]

    def test_maps_each_unrolled_loop_copy_to_the_call_in_the_loop_body(self, tmp_path: Path) -> None:
        source = dedent("""\
            for n in [10, 20]:
                rf = RandomForestClassifier(n_estimators=n)
            """)

        module, source_map = _transform(source, tmp_path)

        loop_body_span = _original_span(source, "RandomForestClassifier(n_estimators=n)")
        assert _mapped_calls(module, source_map, "RandomForestClassifier") == [loop_body_span, loop_body_span]

    def test_maps_each_unfolded_function_copy_to_the_call_in_the_function_body(self, tmp_path: Path) -> None:
        source = dedent("""\
            def train(model, X, y):
                model.fit(X, y)

            train(rf, X, y)
            train(rf2, X, y)
            """)

        module, source_map = _transform(source, tmp_path)

        function_body_span = _original_span(source, "model.fit(X, y)")
        assert function_body_span.lineno == 2
        assert _mapped_calls(module, source_map, "fit") == [function_body_span, function_body_span]

    def test_maps_assignment_created_from_bare_expression_to_the_original_statement(self, tmp_path: Path) -> None:
        source = "model.fit(X, y)\n"

        module, source_map = _transform(source, tmp_path)

        assert _mapped_calls(module, source_map, "fit") == [_original_span(source, "model.fit(X, y)")]
        assignments = list(module.nodes_of_class(nodes.Assign))
        assert len(assignments) == 1
        assert source_map.get(SourceSpan.of(assignments[0])) == _original_span(source, "model.fit(X, y)", node_type=ast.Expr)

    def test_maps_every_transformed_call_to_an_original_call(self, tmp_path: Path) -> None:
        script_paths = sorted(path for path in RESOURCE_SCRIPTS_DIR.glob("*.py") if path.name != "__init__.py")
        assert len(script_paths) > 0

        for script_path in script_paths:
            source = script_path.read_text(encoding="utf-8")
            original_call_spans = {SourceSpan.of(node) for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)}

            module, source_map = _transform(source, tmp_path)

            for call in module.nodes_of_class(nodes.Call):
                original_span = source_map.get(SourceSpan.of(call))
                assert original_span in original_call_spans, f"{script_path.name}: {call.as_string()} -> {original_span}"
