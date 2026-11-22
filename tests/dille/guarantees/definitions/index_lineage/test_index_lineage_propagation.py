"""
Specifications of how operations propagate the index: they keep the index, keep a subset of its entries, give a new
default index, make it unknown, or return arrays without an index. Every expectation is checked against the index that the
libraries produce.
"""

import numpy
import pandas
import sklearn.model_selection
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

from dille.guarantees.calculators.index_lineage import IndexLineage, NoIndex, Range, SameAs, SubsetOf, Unknown
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import FitArgumentTestCase, assert_caused_by, load

_MIXED = "mixed_dataset_with_missing_values"
_NUMERIC = "numeric_uniform_dataset"
_LABELS = "binary_labels"
_IMBALANCED = "imbalanced_binary_labels"
_RECORDS = "keyed_records"
_ROWS = 10000


class _LineageTestCase(FitArgumentTestCase):
    def _walk(self, statements: str, *, data: str = _MIXED, labels: str = _LABELS) -> None:
        self.walk_body(f'X = data[["x1", "x2", "x3", "color"]]\n{statements}\ny = labels["y"]', data=data, labels=labels)

    def _lineage(self, parameter: str = "X") -> IndexLineage:
        lineage = self.fit_property(parameter, "index_lineage")
        return lineage

    def _assert_subset(self, lineage: IndexLineage, *, origin_snippet: str, parent: IndexLineage) -> None:
        assert isinstance(lineage, SubsetOf), lineage
        assert origin_snippet in lineage.origin.node.as_string(), lineage.origin
        assert lineage.parent == parent


class TestIndexKeepingOperations(_LineageTestCase):
    def test_keeps_the_index_and_its_name(self):
        data = load(_MIXED)[["x1", "x2", "x3", "color"]]
        cases = [
            ("X = X.copy()", data.copy()),
            ('X = X.astype("float32", errors="ignore")', data.astype("float32", errors="ignore")),
            ("X = X.fillna(0)", data.fillna(0)),
            ("X = X.bfill()", data.bfill()),
            ('X = X.select_dtypes(include="number")', data.select_dtypes(include="number")),
            ('X = X.sort_values("x2")', data.sort_values("x2")),
            ('X = X.drop(columns=["x1"])', data.drop(columns=["x1"])),
            ('X = X.filter(items=["x1", "x2"])', data.filter(items=["x1", "x2"])),
            ('X = X.rename(columns={"x1": "a"})', data.rename(columns={"x1": "a"})),
            ('X = X.reindex(columns=["x1", "new"])', data.reindex(columns=["x1", "new"])),
            ("X = X.dropna(axis=1)", data.dropna(axis=1)),
            ("X = X.sample(n=2, axis=1)", data.sample(n=2, axis=1)),
            ('X = X.pop("x2")', data.copy().pop("x2")),
            ('X = X[["x1", "x2"]]', data[["x1", "x2"]]),
            ("X = pandas.get_dummies(X)", pandas.get_dummies(data)),
            ('S = X["x2"]\nX = pandas.to_numeric(S)', pandas.to_numeric(data["x2"])),
            ('S = X["color"]\nX = S.map({"red": 1})', data["color"].map(dict(red=1))),
            ("X = sklearn.utils.shuffle(X)", sklearn.utils.shuffle(data)),
        ]
        for statements, expected in cases:
            self._walk(statements)
            assert set(expected.index) == set(data.index), statements
            assert self._lineage() == Range(length=_ROWS), statements
            assert self.fit_property("X", "index_name") is None, statements

    def test_keeps_the_index_of_transformers_with_pandas_output(self):
        statements = (
            'X = X[["x2", "x3"]]\nX = X.dropna()\nscaler = sklearn.preprocessing.StandardScaler()\n'
            '_ = scaler.set_output(transform="pandas")\nX = scaler.fit_transform(X)'
        )
        self._walk(statements)
        self._assert_subset(self._lineage(), origin_snippet="dropna", parent=Range(length=_ROWS))
        data = load(_MIXED)[["x2", "x3"]].dropna()
        output = sklearn.preprocessing.StandardScaler().set_output(transform="pandas").fit_transform(data)
        assert output.index.equals(data.index)

    def test_renames_the_index_without_changing_its_entries(self):
        self._walk('X = X.rename_axis("row")')
        assert self._lineage() == Range(length=_ROWS)
        assert self.fit_property("X", "index_name") == "row"
        self._walk('X = X.rename_axis("row")\nX = X.rename_axis(index={"row": "line"})')
        assert self.fit_property("X", "index_name") == "line"
        self._walk('X = X.rename_axis("row")\nX = X.rename_axis(columns="c")')
        assert self.fit_property("X", "index_name") == "row"


class TestRowSelectingOperations(_LineageTestCase):
    def test_keeps_a_subset_of_the_labels(self):
        data = load(_MIXED)[["x1", "x2", "x3", "color"]]
        cases = [
            ("X = X.dropna()", "dropna", data.dropna()),
            ('X = X.drop_duplicates(subset=["color"])', "drop_duplicates", data.drop_duplicates(subset=["color"])),
            ('X = X.query("x2 > 0")', "query", data.query("x2 > 0")),
            ('X = X[X["x2"] > 0]', "X['x2'] > 0", data[data["x2"] > 0]),
            ("X = X[10:20]", "X[10:20]", data[10:20]),
            ('X = X.loc[X["x2"] > 0]', "X.loc", data.loc[data["x2"] > 0]),
            ("X = X.iloc[:100]", "X.iloc", data.iloc[:100]),
            ("X = X.drop(index=[0, 1])", "drop", data.drop(index=[0, 1])),
            ("X = X.filter(items=[0, 5], axis=0)", "filter", data.filter(items=[0, 5], axis=0)),
            ("X = X.sample(n=10)", "sample", data.sample(n=10)),
            ("X = sklearn.utils.resample(X, replace=False, n_samples=10)", "resample", data.sample(n=10)),
            ("X = sklearn.utils.shuffle(X, n_samples=10)", "shuffle", data.sample(n=10)),
        ]
        for statements, origin_snippet, expected in cases:
            self._walk(statements)
            assert expected.index.isin(data.index).all() and expected.index.is_unique, statements
            self._assert_subset(self._lineage(), origin_snippet=origin_snippet, parent=Range(length=_ROWS))
            assert self.fit_property("X", "index_name") is None, statements

    def test_splits_into_different_subsets(self):
        self.walk_body(
            'X = data[["x1", "x2"]]\ny = labels["y"]\nX, X_test, y, y_test = sklearn.model_selection.train_test_split(X, y)',
            data=_MIXED,
            labels=_LABELS,
        )
        self._assert_subset(self._lineage("X"), origin_snippet="train_test_split", parent=Range(length=_ROWS))
        self._assert_subset(self._lineage("y"), origin_snippet="train_test_split", parent=Range(length=_ROWS))
        assert self._lineage("X").origin.output_idx == 0
        assert self._lineage("y").origin.output_idx == 2
        # The index of the train split of `X` equals that of `y` at runtime, but they are not known to be equal.
        assert self._lineage("X") != self._lineage("y")
        data = load(_MIXED)
        X_train, _, y_train, _ = sklearn.model_selection.train_test_split(data, load(_LABELS)["y"], random_state=0)
        assert X_train.index.equals(y_train.index)

    def test_under_sampling_keeps_a_subset_of_the_labels(self):
        self.walk_body(
            'X = data[["x1", "x2"]]\ny = labels["y"]\nsampler = imblearn.under_sampling.RandomUnderSampler()\n'
            "X, y = sampler.fit_resample(X, y)",
            data=_NUMERIC,
            labels=_IMBALANCED,
        )
        self._assert_subset(self._lineage("X"), origin_snippet="fit_resample", parent=Range(length=_ROWS))
        self._assert_subset(self._lineage("y"), origin_snippet="fit_resample", parent=Range(length=_ROWS))
        data = load(_NUMERIC)[["x1", "x2"]]
        X, y = RandomUnderSampler(random_state=0).fit_resample(data, load(_IMBALANCED)["y"])
        assert X.index.isin(data.index).all() and X.index.is_unique and X.index.equals(y.index)


class TestReindexingOperations(_LineageTestCase):
    def test_gives_a_new_default_index(self):
        data = load(_MIXED)[["x1", "x2", "x3", "color"]]
        cases = [
            ("X = X.reset_index(drop=True)", data.reset_index(drop=True)),
            ("X = X.reset_index()", data.reset_index()),
            ("X = X.sort_values('x2', ignore_index=True)", data.sort_values("x2", ignore_index=True)),
            ("X = X.sample(n=10, ignore_index=True)", data.sample(n=10, ignore_index=True)),
            ("X = pandas.concat([X, X], ignore_index=True)", pandas.concat([data, data], ignore_index=True)),
            ('X = pandas.melt(X, value_vars=["x1", "x2"])', pandas.melt(data, value_vars=["x1", "x2"])),
        ]
        for statements, expected in cases:
            self._walk(statements)
            assert expected.index.equals(pandas.RangeIndex(len(expected))), statements
            assert self._lineage() == Range(length=len(expected)), statements
            assert self.fit_property("X", "index_name") is None, statements

    def test_resamplers_give_a_new_default_index(self):
        self.walk_body(
            'X = data[["x1", "x2"]]\ny = labels["y"]\nsampler = imblearn.over_sampling.RandomOverSampler()\n'
            "X, y = sampler.fit_resample(X, y)",
            data=_NUMERIC,
            labels=_IMBALANCED,
        )
        X, y = RandomOverSampler(random_state=0).fit_resample(load(_NUMERIC)[["x1", "x2"]], load(_IMBALANCED)["y"])
        assert X.index.equals(pandas.RangeIndex(len(X))) and y.index.equals(X.index)
        assert self._lineage("X") == Range(length=len(X))
        assert self._lineage("y") == Range(length=len(y))

    def test_makes_the_index_unknown_when_its_entries_may_repeat_or_change(self):
        data = load(_MIXED)[["x1", "x2", "x3", "color"]]
        cases = [
            ("X = X.sample(n=20000, replace=True)", data.sample(n=20000, replace=True, random_state=0)),
            ("X = sklearn.utils.resample(X)", sklearn.utils.resample(data, random_state=0)),
            ("X = pandas.concat([X, X])", pandas.concat([data, data])),
            ('X = pandas.melt(X, value_vars=["x1", "x2"], ignore_index=False)', pandas.melt(data, ignore_index=False)),
            ("X = X.rename(index={0: 1})", data.rename(index={0: 1})),
            ('X = X.set_index("color")', data.set_index("color")),
        ]
        for statements, expected in cases:
            self._walk(statements)
            assert not expected.index.is_unique, statements
            assert self._lineage() == Unknown(), statements


class TestKeyIndexes(_LineageTestCase):
    def test_sets_a_unique_key_as_a_tracked_index_of_its_own(self):
        self.walk_body('X = records.set_index("id")\ny = X["weight"]', records=_RECORDS)
        lineage = self._lineage()
        assert isinstance(lineage, SameAs)
        assert "set_index" in lineage.origin.node.as_string()
        assert self.fit_property("X", "index_name") == "id"
        assert load(_RECORDS).set_index("id").index.is_unique

    def test_sets_a_duplicated_or_incomplete_key_as_unknown_labels(self):
        records = load(_RECORDS)
        for key in ["key", "group", "value"]:
            self.walk_body(f'X = records.set_index("{key}")\ny = X["weight"]', records=_RECORDS)
            index = records.set_index(key).index
            assert not index.is_unique or index.hasnans, key
            assert self._lineage() == Unknown(), key
            assert self.fit_property("X", "index_name") == key, key

    def test_sets_several_keys_as_unknown_labels(self):
        self.walk_body('X = records.set_index(["id", "group"])\ny = X["weight"]', records=_RECORDS)
        assert self._lineage() == Unknown()


class TestArrayOutputs(_LineageTestCase):
    def test_describes_arrays_as_rows_without_labels(self):
        cases = [
            'X = X[["x2", "x3"]]\nX = numpy.array(X)',
            'X = X[["x2", "x3"]]\nX = numpy.hstack([X, X])',
            'X = X[["x2", "x3"]]\nscaler = sklearn.preprocessing.StandardScaler()\nX = scaler.fit_transform(X)',
            'X = X[["x2", "x3"]]\nscaler = sklearn.preprocessing.StandardScaler()\n_ = scaler.set_output(transform="default")\n'
            "X = scaler.fit_transform(X)",
            'C = X["color"]\nencoder = sklearn.preprocessing.LabelEncoder()\nX = encoder.fit_transform(C)',
        ]
        for statements in cases:
            self._walk(statements)
            assert self._lineage() == NoIndex(), statements
        assert isinstance(numpy.array(load(_MIXED)), numpy.ndarray)

    def test_does_not_resolve_a_global_output_configuration(self):
        self._walk(
            '_ = sklearn.set_config(transform_output="pandas")\nX = X[["x2", "x3"]]\n'
            "scaler = sklearn.preprocessing.StandardScaler()\nX = scaler.fit_transform(X)"
        )
        assert self._lineage() == Unknown()

    def test_gives_frames_of_arrays_a_new_default_index(self):
        self._walk(
            'X = X[["x2", "x3"]]\nX = X.dropna()\nscaler = sklearn.preprocessing.StandardScaler()\n'
            "A = scaler.fit_transform(X)\nX = pandas.DataFrame(A)"
        )
        expected = pandas.DataFrame(sklearn.preprocessing.StandardScaler().fit_transform(load(_MIXED)[["x2", "x3"]].dropna()))
        assert self._lineage() == Range(length=len(expected))


class TestInPlaceMutations(_LineageTestCase):
    # The analysis does not trace assignments to attributes or indexers, which it skips in safe mode, as in production.
    RUN_SAFE = True

    def test_makes_the_index_unknown_after_assigning_it(self):
        for statements in [
            'Z = X\nZ.index = X["x2"]\nX = X.copy()',
            'X.index = X["x2"]\nX = X.copy()',
            "X.loc[20000] = 0\nX = X.copy()",
        ]:
            self._walk(statements)
            assert self._lineage() == Unknown(), statements

    def test_keeps_the_index_after_assigning_values_to_existing_rows(self):
        data = load(_MIXED)[["x1", "x2", "x3", "color"]]
        data.loc[data["x2"] > 0, "x3"] = 0
        assert data.index.equals(pandas.RangeIndex(_ROWS))
        for statements in ['X.loc[X["x2"] > 0, "x3"] = 0\nX = X.copy()', 'X["x9"] = 0\nX = X.copy()']:
            self._walk(statements)
            assert self._lineage() == Range(length=_ROWS), statements

    def test_does_not_resolve_the_name_after_changing_any_index(self):
        self._walk('Z = X.copy()\nZ.index.name = "row"\nX = X.copy()')
        assert self._lineage() == Range(length=_ROWS)
        assert_caused_by(lambda: self.fit_property("X", "index_name"), GuaranteeNotImplementedError)
