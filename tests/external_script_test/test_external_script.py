from tests.util.checker_test_case_with_args import CheckerTestCaseWithArgs
import astroid
from dille.dataset_api_conflict_checker import DatasetApiConflictChecker, DatasetApiConflictCheckerConfig

SCRIPT = """
print("asdf")
"""


class TestExternalScript(CheckerTestCaseWithArgs):
    """Utility test case that allows you to run the linter with a specific external script."""

    CHECKER_CLASS = DatasetApiConflictChecker
    CHECKER_KWARGS = {
        "config": DatasetApiConflictCheckerConfig(
            data_backend="complete_dataset",
            create_precomputed_files_on_close=True,
            global_precomputed_output_file_path=None,
        )
    }

    def test_extenal_script(self):
        body = astroid.parse(SCRIPT)
        self.walk(body)
