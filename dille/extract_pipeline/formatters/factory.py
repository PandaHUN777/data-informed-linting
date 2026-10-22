from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dille.extract_pipeline.formatters.base_formatter import BaseFormatter


_FORMATTERS: Mapping[str, tuple[str, str]] = {
    "html": ("dille.extract_pipeline.formatters.concrete_formatters.html_formatter", "VisHTMLFormatter"),
    "json": ("dille.extract_pipeline.formatters.concrete_formatters.json_formatter", "JSONFormatter"),
    "puml": ("dille.extract_pipeline.formatters.concrete_formatters.puml_formatter", "PlantUMLFormatter"),
    "python": ("dille.extract_pipeline.formatters.concrete_formatters.python_formatter", "PythonFormatter"),
}


def get_formatter_from_string(type_: str, **kwargs: object) -> BaseFormatter:
    formatter_path = _FORMATTERS.get(type_)
    if formatter_path is None:
        raise NotImplementedError(f"_BaseFormatter.from_string with {type_=}")

    module_name, class_name = formatter_path
    formatter_module = import_module(module_name)
    formatter_type = getattr(formatter_module, class_name)
    formatter = formatter_type(**kwargs)
    return formatter


def get_supported_formatting_types() -> list[str]:
    supported = list(_FORMATTERS.keys())
    supported.sort(reverse=True)
    return supported
