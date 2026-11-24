import json
from dataclasses import replace
from pathlib import Path
from textwrap import dedent

from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.util.invocation_counter import RULE_INVOCATION, InvocationCounter
from tests.util.checker_test_case_with_args import DilleCheckerTestCase

TEST_ENDPOINT = "sklearn.neighbors.KNeighborsClassifier"
PASSING_RULE_ID = "TEST-IC-0001"
VIOLATED_RULE_ID = "TEST-IC-0002"
CRASHING_RULE_ID = "TEST-IC-0003"
TEST_RULE_PREFIX = "TEST-IC-"

SOURCE = dedent("""
    import sklearn.neighbors

    first = sklearn.neighbors.KNeighborsClassifier()
    second = sklearn.neighbors.KNeighborsClassifier()
    """)


@rule(rule_id=PASSING_RULE_ID, api_endpoint=TEST_ENDPOINT, tags=["test"])
def passing_rule(context: RuleEvaluationContext) -> bool:
    return True  # The rule always passes.


@rule(rule_id=VIOLATED_RULE_ID, api_endpoint=TEST_ENDPOINT, tags=["test"])
def violated_rule(context: RuleEvaluationContext) -> bool:
    return False  # The rule is always violated, which is not an error.


@rule(rule_id=CRASHING_RULE_ID, api_endpoint=TEST_ENDPOINT, tags=["test"])
def crashing_rule(context: RuleEvaluationContext) -> bool:
    raise RuntimeError("rule crashed")


def test_counts_invocations_per_type_and_entry():
    counter = InvocationCounter()

    counter.count("rule", "R-1", failed_with_error=False)
    counter.count("rule", "R-1", failed_with_error=True)
    counter.count("rule", "R-1", failed_with_error=False)
    counter.count("guarantee", "G-1", failed_with_error=True)

    assert counter.to_dict() == {
        "rule": {"R-1": dict(failed_with_error=1, no_error=2)},
        "guarantee": {"G-1": dict(failed_with_error=1, no_error=0)},
    }


def test_writes_invocation_counts_as_json(tmp_path: Path):
    counter = InvocationCounter()
    counter.count("rule", "R-1", failed_with_error=False)
    output_path = tmp_path.joinpath("nested", "counts.json")

    counter.write(output_path)

    with open(output_path, encoding="utf-8") as output_file:
        written = json.load(output_file)
    assert written == {"rule": {"R-1": dict(failed_with_error=0, no_error=1)}}


def test_converts_string_invocation_counts_path_to_path():
    config = DatasetApiConflictCheckerConfig.from_dict(dict(invocation_counts_output_file_path="out/counts.json"))

    assert config.invocation_counts_output_file_path == Path("out/counts.json")
    assert config.to_dict()["invocation_counts_output_file_path"] == str(Path("out/counts.json"))


def test_disables_writing_invocation_counts_by_default():
    config = DatasetApiConflictCheckerConfig()

    assert config.write_invocation_counts_on_close is False


class TestInvocationCounting(DilleCheckerTestCase):
    # Safe mode is enabled so the crashing rule is reported as an error rather than failing the test.
    RUN_SAFE = True
    TARGET_RULES = [TEST_RULE_PREFIX]
    TEST_RULES = [passing_rule, violated_rule, crashing_rule]
    TEST_GUARANTEES = list()

    def test_counts_relevant_rule_invocations_by_error_outcome(self):
        self.walk_script(SOURCE)

        counts = self.checker.state.invocation_counter.to_dict()
        assert counts == {
            RULE_INVOCATION: {
                PASSING_RULE_ID: dict(failed_with_error=0, no_error=2),
                VIOLATED_RULE_ID: dict(failed_with_error=0, no_error=2),
                CRASHING_RULE_ID: dict(failed_with_error=2, no_error=0),
            }
        }

    def test_writes_invocation_counts_on_close_when_enabled(self, tmp_path: Path):
        output_path = tmp_path.joinpath("counts.json")
        self._use_config(write_invocation_counts_on_close=True, invocation_counts_output_file_path=output_path)
        self.walk_script(SOURCE)

        self.checker.close()

        with open(output_path, encoding="utf-8") as output_file:
            written = json.load(output_file)
        assert written[RULE_INVOCATION][CRASHING_RULE_ID] == dict(failed_with_error=2, no_error=0)

    def test_does_not_write_invocation_counts_on_close_when_disabled(self, tmp_path: Path):
        output_path = tmp_path.joinpath("counts.json")
        self._use_config(write_invocation_counts_on_close=False, invocation_counts_output_file_path=output_path)
        self.walk_script(SOURCE)

        self.checker.close()

        assert not output_path.exists()

    def _use_config(self, **config_overrides) -> None:
        config = replace(DatasetApiConflictCheckerConfig(), **config_overrides)
        self.CHECKER_KWARGS = dict(config=config)
