import logging

import pytest
import regex as re

from tests.util.dille_bulk_checker_test_case import DilleBulkCheckerTestCase


@pytest.mark.order("last")
class TestBulk(DilleBulkCheckerTestCase):
    """
    This is a catch-all test, testing all scenarios that are tested in other test cases,
    and seeing if the evaluation module logs any errors, expecting there to be none.
    """

    __init__ = object.__init__

    @classmethod
    def setup_class(cls):
        cls._bulk_executor = DilleBulkCheckerTestCase()

    def test_no_errors(self):
        """
        This test case runs all of the used script-data set combinations, allowing you to
        run higher-order tests on their outputs (identifying errors and the like).
        """
        not_implemented_pattern = re.compile(rf".*{str(NotImplementedError.__qualname__)}.*")
        print(not_implemented_pattern)

        has_error = False
        msg = ""
        for (path, script, datasets), logs in zip(self._bulk_executor.collected_args, self._bulk_executor.get_logs()):
            errors = [log for levelno, log in logs if levelno == logging.ERROR]
            errors = [log for log in errors if not not_implemented_pattern.search(log)]
            if len(errors) == 0:
                continue
            has_error = True
            msg += (
                f'Script "{script}" with datasets "{", ".join(datasets)}" from "{str(path)}" '
                + "has failing evaluations {}\n\n".format(", ".join([f"\n'{error}'" for error in logs]))
            )
        assert not has_error, msg

    def test_number_of_flags(self):
        # This only captures non-depricated logs.
        violation_regex = re.compile(
            r'^Call to "(?P<class_name>[\w\.]+)" violated (?P<rule_count>\d+) rules: (?P<violations>.*)$'
        )
        total_flags = 0
        for i, logs in enumerate(self._bulk_executor.get_logs()):
            logs = [log for levelno, log in logs if levelno == logging.INFO and violation_regex.search(log)]
            flag_count = len(logs)
            total_flags += flag_count
            logging.getLogger(__name__).info(f"({i}) Found {len(logs)} violations.")

        # Sanity check to make sure that we actually tested something.
        assert total_flags > 0
