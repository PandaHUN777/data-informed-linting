"""
Specifications of the index of the results of scikit-learn: transformers (see `calculate_transformer_index_property`),
functions and methods that return arrays, and the functions that split or sample the rows (TTS-0003, SHF-0003, and
RES-0003). Every expectation is checked against the index that scikit-learn produces.
"""

import pytest
import sklearn.model_selection
import sklearn.preprocessing
import sklearn.utils

from dille.guarantees.calculators.index_lineage import NoIndex, Range, Unknown
from tests.dille.guarantees.guarantee_test_util import load
from tests.dille.guarantees.index_lineage_test_util import LABELS, MIXED, ROWS, IndexLineageTestCase


class TestTransformerIndex(IndexLineageTestCase):
    def test_keeps_the_index_of_transformers_with_pandas_output(self):
        statements = (
            'X = X[["x2", "x3"]]\nX = X.dropna()\nscaler = sklearn.preprocessing.StandardScaler()\n'
            '_ = scaler.set_output(transform="pandas")\nX = scaler.fit_transform(X)'
        )
        self.walk_statements(statements)
        self.assert_subset(self.lineage(), origin_snippet="dropna", parent=Range(length=ROWS))
        data = load(MIXED)[["x2", "x3"]].dropna()
        output = sklearn.preprocessing.StandardScaler().set_output(transform="pandas").fit_transform(data)
        assert output.index.equals(data.index)

    @pytest.mark.parametrize(
        "statements",
        [
            'X = X[["x2", "x3"]]\nscaler = sklearn.preprocessing.StandardScaler()\nX = scaler.fit_transform(X)',
            'X = X[["x2", "x3"]]\nscaler = sklearn.preprocessing.StandardScaler()\n_ = scaler.set_output(transform="default")\n'
            "X = scaler.fit_transform(X)",
            'C = X["color"]\nencoder = sklearn.preprocessing.LabelEncoder()\nX = encoder.fit_transform(C)',
        ],
    )
    def test_describes_arrays_as_rows_without_an_index(self, statements: str):
        self.walk_statements(statements)
        assert self.lineage() == NoIndex()

    def test_does_not_resolve_a_global_output_configuration(self):
        self.walk_statements(
            '_ = sklearn.set_config(transform_output="pandas")\nX = X[["x2", "x3"]]\n'
            "scaler = sklearn.preprocessing.StandardScaler()\nX = scaler.fit_transform(X)"
        )
        assert self.lineage() == Unknown()


class TestSamplingIndex(IndexLineageTestCase):
    def test_keeps_the_index_when_shuffling(self):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        assert set(sklearn.utils.shuffle(data).index) == set(data.index)
        self.walk_statements("X = sklearn.utils.shuffle(X)")
        assert self.lineage() == Range(length=ROWS)
        assert self.fit_property("X", "index_name") is None

    @pytest.mark.parametrize(
        "statements,origin_snippet",
        [
            ("X = sklearn.utils.resample(X, replace=False, n_samples=10)", "resample"),
            ("X = sklearn.utils.shuffle(X, n_samples=10)", "shuffle"),
        ],
    )
    def test_keeps_a_subset_of_the_index_when_sampling_without_replacement(self, statements: str, origin_snippet: str):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        sample = sklearn.utils.resample(data, replace=False, n_samples=10, random_state=0)
        assert sample.index.isin(data.index).all() and sample.index.is_unique
        self.walk_statements(statements)
        self.assert_subset(self.lineage(), origin_snippet=origin_snippet, parent=Range(length=ROWS))
        assert self.fit_property("X", "index_name") is None

    def test_makes_the_index_unknown_when_sampling_with_replacement(self):
        data = load(MIXED)[["x1", "x2", "x3", "color"]]
        assert not sklearn.utils.resample(data, random_state=0).index.is_unique
        self.walk_statements("X = sklearn.utils.resample(X)")
        assert self.lineage() == Unknown()
        assert self.fit_property("X", "index_name") is None

    def test_splits_into_different_subsets(self):
        self.walk_body(
            'X = data[["x1", "x2"]]\ny = labels["y"]\nX, X_test, y, y_test = sklearn.model_selection.train_test_split(X, y)',
            data=MIXED,
            labels=LABELS,
        )
        self.assert_subset(self.lineage("X"), origin_snippet="train_test_split", parent=Range(length=ROWS))
        self.assert_subset(self.lineage("y"), origin_snippet="train_test_split", parent=Range(length=ROWS))
        assert self.lineage("X").origin.output_idx == 0
        assert self.lineage("y").origin.output_idx == 2
        # The index of the train split of `X` equals that of `y` at runtime, but they are not known to be equal.
        assert self.lineage("X") != self.lineage("y")
        X_train, _, y_train, _ = sklearn.model_selection.train_test_split(load(MIXED), load(LABELS)["y"], random_state=0)
        assert X_train.index.equals(y_train.index)
