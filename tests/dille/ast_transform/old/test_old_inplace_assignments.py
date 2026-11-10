"""Specifies the old `InplaceToExplicitAssignment` transformation."""

import ast
from textwrap import dedent

import astor

from dille.ast_transformation.old.steps.inplace_assignments import InplaceToExplicitAssignment


def _transform(source: str) -> str:
    tree = ast.parse(source)
    transformed_tree = InplaceToExplicitAssignment().visit(tree)
    transformed_code = astor.to_source(transformed_tree)
    return transformed_code


class TestInplaceToExplicitAssignment:
    def test_rewrites_inplace_call_statement_to_explicit_assignment(self) -> None:
        transformed_code = _transform("df.dropna(axis=0, inplace=True)\n")

        assert transformed_code == "df = df.dropna(axis=0)\n"

    def test_rewrites_inplace_call_statement_in_nested_block(self) -> None:
        source = dedent("""\
            if condition:
                df.dropna(inplace=True)
            """)

        transformed_code = _transform(source)

        assert transformed_code == "if condition:\n    df = df.dropna()\n"

    def test_rewrites_call_statement_with_unresolvable_inplace_value(self) -> None:
        # The value cannot be resolved statically, so the call is assumed to be in place.
        transformed_code = _transform("df.dropna(inplace=flag)\n")

        assert transformed_code == "df = df.dropna()\n"

    def test_leaves_call_statement_with_disabled_inplace_unchanged(self) -> None:
        # The result is discarded, so reassigning `df` would change the semantics.
        transformed_code = _transform("df.dropna(inplace=False)\n")

        assert transformed_code == "df.dropna(inplace=False)\n"

    def test_leaves_assigned_call_with_disabled_inplace_unchanged(self) -> None:
        transformed_code = _transform("df = df.dropna(inplace=False)\n")

        assert transformed_code == "df = df.dropna(inplace=False)\n"

    def test_leaves_inplace_call_in_expression_unchanged(self) -> None:
        # An assignment cannot replace a call that is part of an expression.
        transformed_code = _transform("result = df.dropna(inplace=True)\n")

        assert transformed_code == "result = df.dropna(inplace=True)\n"
