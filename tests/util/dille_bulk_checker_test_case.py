import logging
import os
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import ClassVar, Iterable

import astroid
import astroid.nodes as nodes
from pylint.testutils.output_line import MessageTest

from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.util.dille_file_names import dille_file_name
from tests.resources.resource_management import DEFAULT_PRECOMPUTED_DIRECTORY, load_data_based_script
from tests.util.capture_log_handler import CaptureLogHandler
from tests.util.checker_test_case_with_args import DilleCheckerTestCase

_SOURCE_METHODS = {"load_data_based_script", "load_data_based_script_as_ast"}

_INDIVIDUAL_RULES_PATHS = [
    Path("tests/dille/rules/evaluators").absolute().resolve(),
    Path("tests/dille/rules/definitions").absolute().resolve(),
]


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BulkTestResult:
    logs: list[tuple[int, str]]
    flags: list[MessageTest]


class DilleBulkCheckerTestCase:
    """Shared discovery, execution, and result caching for bulk checker tests."""

    CONFIG: ClassVar[DatasetApiConflictCheckerConfig] = DatasetApiConflictCheckerConfig(
        data_backend="complete_dataset",
        create_precomputed_files_on_close=True,
        precompute_writer_type="pickle",
        global_precomputed_output_file_path=Path(dille_file_name("precomputed.pickle")),
    )
    _results: ClassVar[dict[tuple[DatasetApiConflictCheckerConfig, str, tuple[str, ...]], BulkTestResult]] = dict()

    def __init__(self) -> None:
        self.collected_args = self.discover_test_args()

    @staticmethod
    @cache
    def discover_test_args() -> tuple[tuple[Path, str, tuple[str, ...]], ...]:
        """Discover all dataset-backed rule tests once for every bulk test class."""
        collected_args = set()
        for individual_rules_path in _INDIVIDUAL_RULES_PATHS:
            for file_path in _iterate_all_files(individual_rules_path):
                with open(file_path, "r", encoding="utf-8") as py_file:
                    py_code = py_file.read()
                tree = astroid.parse(py_code)
                for call in tree.nodes_of_class(nodes.Call):
                    if not hasattr(call.func, "name") or call.func.name not in _SOURCE_METHODS:
                        continue
                    script = call.args[0]
                    datasets = call.args[1]
                    if (
                        not isinstance(script, nodes.Const)
                        or not isinstance(datasets, (nodes.List, nodes.Tuple))
                        or any(not isinstance(element, nodes.Const) for element in datasets.elts)
                    ):
                        continue
                    collected_args.add((file_path, script.value, tuple(element.value for element in datasets.elts)))
        if not collected_args:
            raise ValueError("Did not collect any test cases")
        result = tuple(sorted(collected_args))
        logger.info(f"Collected {len(result)} bulk test arguments.")
        return result

    def get_logs(self) -> list[list[tuple[int, str]]]:
        results = self._get_results()
        logs = [result.logs for result in results]
        return logs

    def get_flags(self) -> list[list[MessageTest]]:
        results = self._get_results()
        flags = [result.flags for result in results]
        return flags

    def _get_results(self) -> list[BulkTestResult]:
        results = list()
        for _, script, datasets in self.collected_args:
            config = self._config_for_script(script, datasets)
            key = (config, script, datasets)
            if key not in self._results:
                self._results[key] = self._run_case(script, datasets, config)
            results.append(self._results[key])
        return results

    def _config_for_script(self, script: str, datasets: tuple[str, ...]) -> DatasetApiConflictCheckerConfig:
        config = self.CONFIG
        output_path = self._precomputed_path(script, datasets)
        if config.create_precomputed_files_on_close and config.global_precomputed_output_file_path is not None:
            config = replace(
                config,
                global_precomputed_output_file_path=output_path,
                global_precomputed_input_file_path=None,
            )
        elif config.data_backend == "precomputed" and config.global_precomputed_input_file_path is not None:
            config = replace(
                config,
                global_precomputed_output_file_path=None,
                global_precomputed_input_file_path=output_path,
            )
        elif config.create_precomputed_files_on_close or config.data_backend == "precomputed":
            suffix = "_".join((Path(script).stem, *datasets))
            config = replace(
                config,
                local_precomputed_properties_file_name_format=dille_file_name(
                    f"precomputed_{{file_name}}_{suffix}.pickle", hidden=True
                ),
            )
        return config

    def _precomputed_path(self, script: str, datasets: tuple[str, ...]) -> Path:
        dataset_suffix = "_".join(datasets)
        file_name = dille_file_name(f"precomputed_{Path(script).stem}_{dataset_suffix}.pickle")
        path = DEFAULT_PRECOMPUTED_DIRECTORY.joinpath(file_name)
        return path

    def _run_case(self, script: str, datasets: tuple[str, ...], config: DatasetApiConflictCheckerConfig) -> BulkTestResult:
        linter_test_case = DilleCheckerTestCase()
        linter_test_case.CHECKER_KWARGS = dict(config=config)
        linter_test_case.setup_method()
        tracer = CaptureLogHandler(CaptureLogHandler.ALL)
        evaluator_logger = logging.getLogger("dille.rules.evaluator")
        try:
            with tracer.listen(evaluator_logger):
                source = load_data_based_script(script, list(datasets))
                linter_test_case.walk_script(source)
            flags = linter_test_case.linter.release_messages()
        finally:
            linter_test_case.checker.close()
        result = BulkTestResult(logs=tracer.messages, flags=flags)
        return result


def _iterate_all_files(path: Path) -> Iterable[Path]:
    for base, _, files in os.walk(path):
        base_path = Path(base)
        for file in files:
            if not file.endswith(".py"):
                continue
            file_path = base_path.joinpath(file)
            yield file_path
