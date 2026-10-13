from types import SimpleNamespace

import astroid

from dille.tracing.property_resolver import PropertyResolver


def test_get_properties_treats_a_string_as_one_property(monkeypatch):
    resolver = object.__new__(PropertyResolver)
    node = astroid.extract_node("data")
    monkeypatch.setattr(resolver, "_resolve_column_name", lambda _node, _any, column: column)
    monkeypatch.setattr(
        resolver,
        "_resolve_property",
        lambda context: SimpleNamespace(value=["first", "second"] if context.property_name == "columns" else 4),
    )

    assert resolver.get_properties(node=node, properties="columns") == ["first", "second"]
    assert resolver.get_properties(node=node, properties=("mean", "std")) == [4, 4]
