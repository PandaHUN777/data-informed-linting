from dataclasses import replace
from pathlib import Path

import pytest
from pylint.testutils.output_line import MessageTest

from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.util.dille_file_names import dille_file_name
from tests.util.dille_bulk_checker_test_case import DilleBulkCheckerTestCase

GLOBAL_PRECOMPUTED_FILE_PATH = Path(dille_file_name("precomputed.pickle"))
LOCAL_PRECOMPUTED_FILE_NAME_FORMAT = dille_file_name("precomputed_{file_name}.pickle", hidden=True)

SAMPLED_GLOBAL_CONFIG = DatasetApiConflictCheckerConfig(
    data_backend="complete_dataset",
    create_precomputed_files_on_close=True,
    global_precomputed_output_file_path=GLOBAL_PRECOMPUTED_FILE_PATH,
    precompute_writer_type="pickle",
    rule_include_tags=("data",),
)

PRECOMP_GLOBAL_CONFIG = DatasetApiConflictCheckerConfig(
    data_backend="precomputed",
    create_precomputed_files_on_close=False,
    global_precomputed_input_file_path=GLOBAL_PRECOMPUTED_FILE_PATH,
    precompute_loader_type="pickle",
    rule_include_tags=("data",),
)

SAMPLED_LOCAL_CONFIG = replace(
    SAMPLED_GLOBAL_CONFIG,
    global_precomputed_output_file_path=None,
    local_precomputed_properties_file_name_format=LOCAL_PRECOMPUTED_FILE_NAME_FORMAT,
    rule_include_tags=("data",),
)
PRECOMP_LOCAL_CONFIG = replace(
    PRECOMP_GLOBAL_CONFIG,
    global_precomputed_input_file_path=None,
    local_precomputed_properties_file_name_format=LOCAL_PRECOMPUTED_FILE_NAME_FORMAT,
    rule_include_tags=("data",),
)


@pytest.mark.order("last")
class TestPrecomputedWritingAndLoading(DilleBulkCheckerTestCase):
    """Test that complete-dataset and precomputed analyses produce equivalent flags."""

    __init__ = object.__init__

    @classmethod
    def setup_class(cls):
        cls._bulk_executor = DilleBulkCheckerTestCase()

    def test_equivalent_flags_real_data_and_global_precomputed(self):
        sampled_flags = self._flags_for(SAMPLED_GLOBAL_CONFIG)
        precomputed_flags = self._flags_for(PRECOMP_GLOBAL_CONFIG)
        self._assert_equivalent_flags(sampled_flags, precomputed_flags)

    def test_equivalent_flags_real_data_and_local_precomputed(self):
        sampled_flags = self._flags_for(SAMPLED_LOCAL_CONFIG)
        precomputed_flags = self._flags_for(PRECOMP_LOCAL_CONFIG)
        self._assert_equivalent_flags(sampled_flags, precomputed_flags)

    def _flags_for(self, config: DatasetApiConflictCheckerConfig) -> list[list[MessageTest]]:
        self._bulk_executor.CONFIG = config
        flags = self._bulk_executor.get_flags()
        return flags

    def _assert_equivalent_flags(
        self, expected_flags: list[list[MessageTest]], received_flags: list[list[MessageTest]]
    ) -> None:
        assert len(expected_flags) == len(received_flags)
        for first_messages, second_messages in zip(expected_flags, received_flags):
            assert len(first_messages) == len(second_messages), (
                f"The number of returned messages is different. " f"Expected {first_messages}, received {second_messages}"
            )
            assert all(
                any(self._are_similar_messages(message_a, message_b) for message_a in first_messages)
                for message_b in second_messages
            ), f"Could not match all messages. Expected {first_messages}, received {second_messages}"

    def _are_similar_messages(self, message_a: MessageTest, message_b: MessageTest) -> bool:
        keys = ["msg_id", "line", "end_line", "col_offset", "end_col_offset"]
        result = all(getattr(message_a, key) == getattr(message_b, key) for key in keys)
        return result
