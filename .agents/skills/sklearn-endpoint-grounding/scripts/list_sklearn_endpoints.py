"""Generate a temporary inventory of public callable scikit-learn estimator methods."""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from sklearn.utils import all_estimators

from dille.util.dille_file_names import dille_file_name


def get_public_module(private_module_path):
    """
    Converts 'sklearn.ensemble._forest' -> 'sklearn.ensemble'
    """
    parts = private_module_path.split('.')
    public_parts = [p for p in parts if not p.startswith('_')]
    return '.'.join(public_parts)

def build_inventory() -> dict[str, Any]:
    """Return estimator metadata and fully qualified public method endpoints."""
    estimators: dict[str, dict[str, Any]] = {}
    for name, estimator in all_estimators():
        methods = sorted(
            method_name
            for method_name in dir(estimator)
            if not method_name.startswith("_") and callable(getattr(estimator, method_name))
        )
        estimators[name] = {
            "module": get_public_module(estimator.__module__),
            "methods": methods,
            "endpoints": [f"{name}.{method}" for method in methods],
        }

    return {
        "metadata": {
            "generated_at": datetime.now(UTC).isoformat(),
            "python_version": platform.python_version(),
            "scikit_learn_version": version("scikit-learn"),
        },
        "estimators": estimators,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a fresh scikit-learn estimator endpoint inventory outside the repository."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output path. Defaults to a unique file in the system temporary directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output
    if output_path is None:
        temp_dir_name = dille_file_name("sklearn_endpoints_")
        temporary_directory = Path(tempfile.mkdtemp(prefix=temp_dir_name))
        temp_file_name = dille_file_name(f"sklearn_endpoints.json")
        output_path = temporary_directory.joinpath(temp_file_name)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(build_inventory(), indent=2) + "\n", encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
