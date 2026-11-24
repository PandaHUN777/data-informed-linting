"""
Specifications of the index of the results of imbalanced-learn samplers: `RandomUnderSampler` keeps a subset of the index
(US-0009), whereas the other samplers give a new default index (see `calculate_resampled_index_property`). Every
expectation is checked against the index that imbalanced-learn produces.
"""

import pandas
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

from dille.guarantees.calculators.index_lineage import Range
from tests.dille.guarantees.guarantee_test_util import load
from tests.dille.guarantees.index_lineage_test_util import IMBALANCED, NUMERIC, ROWS, IndexLineageTestCase


class TestSamplerIndex(IndexLineageTestCase):
    def _walk_sampler(self, sampler: str) -> None:
        self.walk_body(
            f'X = data[["x1", "x2"]]\ny = labels["y"]\nsampler = imblearn.{sampler}()\nX, y = sampler.fit_resample(X, y)',
            data=NUMERIC,
            labels=IMBALANCED,
        )

    def test_under_sampling_keeps_a_subset_of_the_index(self):
        self._walk_sampler("under_sampling.RandomUnderSampler")
        self.assert_subset(self.lineage("X"), origin_snippet="fit_resample", parent=Range(length=ROWS))
        self.assert_subset(self.lineage("y"), origin_snippet="fit_resample", parent=Range(length=ROWS))
        data = load(NUMERIC)[["x1", "x2"]]
        X, y = RandomUnderSampler(random_state=0).fit_resample(data, load(IMBALANCED)["y"])
        assert X.index.isin(data.index).all() and X.index.is_unique and X.index.equals(y.index)

    def test_over_sampling_gives_a_new_default_index(self):
        self._walk_sampler("over_sampling.RandomOverSampler")
        X, y = RandomOverSampler(random_state=0).fit_resample(load(NUMERIC)[["x1", "x2"]], load(IMBALANCED)["y"])
        assert X.index.equals(pandas.RangeIndex(len(X))) and y.index.equals(X.index)
        assert self.lineage("X") == Range(length=len(X))
        assert self.lineage("y") == Range(length=len(y))
        assert self.fit_property("X", "index_name") is None
