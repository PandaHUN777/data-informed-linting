"""
Specifications of the frame that `DataFrame.pop` mutates in place. The preprocessing only rewrites in-place calls with an
`inplace` argument into assignments, so the analysis keeps the frame as it was before the call (#74).
"""

import pytest

from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, load

_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"


class TestPopMutation(FitArgumentTestCase):
    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="`DataFrame.pop` removes the column from the frame in place, which is not traced (#74)",
    )
    def test_removes_the_popped_column_from_the_frame(self):
        data = load(_MIXED)[["x1", "x2", "x3"]]
        _ = data.pop("x2")
        self.walk_body('X = data[["x1", "x2", "x3"]]\nS = X.pop("x2")\ny = labels["y"]', data=_MIXED, labels=_LABELS)
        columns = self.fit_property("X", "columns")
        # The analysis still includes the popped column `x2`.
        assert list(columns) == list(data.columns) == ["x1", "x3"]
