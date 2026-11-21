"""Specifications of the `shape` of the `pandas.Series` constructor with a given index, compared with pandas."""

import pandas

from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, load

_LABELS = "binary_labels"


class TestSeriesConstructorShape(FitArgumentTestCase):
    def test_takes_the_length_of_the_index_of_a_frame(self):
        labels = load(_LABELS)
        for statements, expected in [
            ("X = pandas.Series(0, index=labels.index)", pandas.Series(0, index=labels.index)),
            ("S = labels['y']\nX = pandas.Series(S, index=[0, 1, 20000])", pandas.Series(labels["y"], index=[0, 1, 20000])),
        ]:
            self.walk_body(f'{statements}\ny = labels["y"]', labels=_LABELS)
            assert self.fit_property("X", "shape") == expected.shape, statements
