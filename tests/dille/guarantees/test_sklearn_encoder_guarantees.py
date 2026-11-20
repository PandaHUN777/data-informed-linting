"""
Specifications of the guarantees of scikit-learn encoders and of estimator outputs, compared with the values that
scikit-learn calculates.
"""

import numpy
import pandas
import pytest
import sklearn.decomposition
import sklearn.feature_extraction
import sklearn.preprocessing

from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from tests.dille.guarantees.guarantee_test_util import (
    FitArgumentTestCase,
    assert_caused_by,
    assert_correlations_equal,
    assert_not_derivable,
    load,
)

_NUMERIC = "numeric_uniform_dataset"
_MIXED = "mixed_dataset_with_missing_values"
_LABELS = "binary_labels"
_MULTICLASS_LABELS = "multiclass_labels"


def _dense(matrix) -> numpy.ndarray:
    dense = matrix.toarray() if hasattr(matrix, "toarray") else numpy.asarray(matrix)
    return dense


def _frame(matrix, columns: list) -> pandas.DataFrame:
    frame = pandas.DataFrame(_dense(matrix), columns=columns)
    return frame


class _EncoderTestCase(FitArgumentTestCase):
    def _walk(self, body: str, *, data: str = _MIXED, labels: str = _LABELS) -> None:
        self.walk_body(body, data=data, labels=labels)

    def _assert_column_statistics(self, parameter: str, expected: pandas.DataFrame) -> None:
        for column in expected.columns:
            assert self.fit_property(parameter, "nunique", column) == expected[column].nunique(), column
            assert self.fit_property(parameter, "hasna", column) is False, column


class TestOneHotEncoderGuarantees(_EncoderTestCase):
    def _walk_encoder(self, columns: list[str], arguments: str = "") -> None:
        self._walk(f"""
            frame = data[{columns!r}]
            encoder = sklearn.preprocessing.OneHotEncoder({arguments})
            X = encoder.fit_transform(frame)
            y = labels["y"]
            """)

    @pytest.mark.parametrize(
        ("columns", "arguments", "keywords"),
        [
            (["size"], "", dict()),
            (["color", "size"], "", dict()),
            (["color"], "min_frequency=0.25", dict(min_frequency=0.25)),
            (["color"], "min_frequency=2000", dict(min_frequency=2000)),
            (["color", "size"], "max_categories=2", dict(max_categories=2)),
            (["color", "size"], 'drop="first"', dict(drop="first")),
            (["color", "size"], 'drop="if_binary"', dict(drop="if_binary")),
            (["color", "size"], 'drop=["green", "small"]', dict(drop=["green", "small"])),
            (["color"], "dtype=numpy.int32, sparse_output=False", dict(dtype=numpy.int32, sparse_output=False)),
        ],
    )
    def test_calculates_indicators(self, columns: list[str], arguments: str, keywords: dict) -> None:
        self._walk_encoder(columns, arguments)
        frame = load(_MIXED)[columns]
        encoder = sklearn.preprocessing.OneHotEncoder(**keywords)
        names = encoder.fit(frame).get_feature_names_out().tolist()
        expected = _frame(encoder.transform(frame), names)
        assert self.fit_property("X", "columns") == names, arguments
        assert self.fit_property("X", "column_count") == len(names), arguments
        assert self.fit_property("X", "shape") == expected.shape, arguments
        self._assert_column_statistics("X", expected)
        for column in names:
            assert self.fit_property("X", "value_counts", column) == expected[column].value_counts().to_dict(), column

    def test_calculates_correlations_of_a_single_column(self) -> None:
        self._walk_encoder(["color"])
        frame = load(_MIXED)[["color"]]
        encoder = sklearn.preprocessing.OneHotEncoder()
        names = encoder.fit(frame).get_feature_names_out().tolist()
        expected = _frame(encoder.transform(frame), names)
        for column in names:
            expected_correlation = {other: expected[column].corr(expected[other], method="spearman") for other in names}
            assert_correlations_equal(self.fit_property("X", "spearman", column), expected_correlation)

    def test_correlations_across_columns_are_not_derivable(self) -> None:
        self._walk_encoder(["color", "size"])
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "size_small"), guarantee_prefix="OHE-0003")

    def test_transform_uses_the_fitted_categories(self) -> None:
        self._walk("""
            frame = data[["color"]]
            frame = frame.dropna()
            encoder = sklearn.preprocessing.OneHotEncoder(handle_unknown="ignore")
            _ = encoder.fit(frame)
            other = data[["color"]]
            X = encoder.transform(other)
            y = labels["y"]
            """)
        data = load(_MIXED)
        encoder = sklearn.preprocessing.OneHotEncoder(handle_unknown="ignore").fit(data[["color"]].dropna())
        names = encoder.get_feature_names_out().tolist()
        expected = _frame(encoder.transform(data[["color"]]), names)
        assert self.fit_property("X", "columns") == names
        self._assert_column_statistics("X", expected)
        assert self.fit_property("X", "value_counts", "color_red") == expected["color_red"].value_counts().to_dict()
        assert_correlations_equal(
            self.fit_property("X", "spearman", "color_red"),
            {other: expected["color_red"].corr(expected[other], method="spearman") for other in names},
        )

    def test_rejects_unknown_categories(self) -> None:
        self._walk("""
            frame = data[["color"]]
            frame = frame.dropna()
            encoder = sklearn.preprocessing.OneHotEncoder()
            _ = encoder.fit(frame)
            other = data[["color"]]
            X = encoder.transform(other)
            y = labels["y"]
            """)
        assert_caused_by(lambda: self.fit_property("X", "columns"), ValueError)

    @pytest.mark.parametrize(
        "arguments",
        ['drop="first", min_frequency=2000', 'categories=[["red", "green", "blue"]]'],
    )
    def test_rejects_unsupported_configurations(self, arguments: str) -> None:
        self._walk_encoder(["color"], arguments)
        assert_caused_by(lambda: self.fit_property("X", "columns"), GuaranteeNotImplementedError)


class TestLabelBinarizerGuarantees(_EncoderTestCase):
    @pytest.mark.parametrize("labels", [_LABELS, _MULTICLASS_LABELS])
    def test_label_binarizer(self, labels: str) -> None:
        self._walk(
            """
            X = data[["x3"]]
            binarizer = sklearn.preprocessing.LabelBinarizer()
            y = binarizer.fit_transform(labels["y"])
            """,
            labels=labels,
        )
        expected = pandas.DataFrame(sklearn.preprocessing.LabelBinarizer().fit_transform(load(labels)["y"]))
        self._assert_binarized(expected)

    @pytest.mark.parametrize(
        ("classes", "labels"),
        [("[0, 1]", _LABELS), ("[2, 0, 1]", _MULTICLASS_LABELS), ("[1]", _LABELS), ("[0, 1, 7]", _LABELS)],
    )
    def test_label_binarize(self, classes: str, labels: str) -> None:
        self._walk(
            f"""
            X = data[["x3"]]
            y = sklearn.preprocessing.label_binarize(labels["y"], classes={classes}, neg_label=-1)
            """,
            labels=labels,
        )
        expected = pandas.DataFrame(
            sklearn.preprocessing.label_binarize(load(labels)["y"], classes=eval(classes), neg_label=-1)
        )
        self._assert_binarized(expected)

    def _assert_binarized(self, expected: pandas.DataFrame) -> None:
        columns = list(expected.columns)
        assert self.fit_property("y", "columns") == columns
        assert self.fit_property("y", "shape") == expected.shape
        self._assert_column_statistics("y", expected)
        for column in columns:
            expected_correlation = {other: expected[column].corr(expected[other], method="spearman") for other in columns}
            assert_correlations_equal(self.fit_property("y", "spearman", column), expected_correlation)


class TestDictVectorizerGuarantees(_EncoderTestCase):
    def _walk_vectorizer(self, columns: list[str]) -> None:
        self._walk(f"""
            frame = data[{columns!r}]
            records = frame.to_dict("records")
            vectorizer = sklearn.feature_extraction.DictVectorizer()
            X = vectorizer.fit_transform(records)
            y = labels["y"]
            """)

    def test_encodes_strings_and_passes_numbers_through(self) -> None:
        self._walk_vectorizer(["x3", "size"])
        records = load(_MIXED)[["x3", "size"]].to_dict("records")
        vectorizer = sklearn.feature_extraction.DictVectorizer()
        expected = _frame(vectorizer.fit_transform(records), vectorizer.get_feature_names_out().tolist())
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "shape") == expected.shape
        self._assert_column_statistics("X", expected)
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x3"), guarantee_prefix="DV-0001")

    def test_calculates_correlations_of_a_single_string_column(self) -> None:
        self._walk_vectorizer(["size"])
        records = load(_MIXED)[["size"]].to_dict("records")
        vectorizer = sklearn.feature_extraction.DictVectorizer()
        expected = _frame(vectorizer.fit_transform(records), vectorizer.get_feature_names_out().tolist())
        column = expected.columns[0]
        expected_correlation = {other: expected[column].corr(expected[other], method="spearman") for other in expected}
        assert_correlations_equal(self.fit_property("X", "spearman", column), expected_correlation)

    def test_rejects_strings_with_missing_values(self) -> None:
        self._walk_vectorizer(["color"])
        assert_caused_by(lambda: self.fit_property("X", "columns"), GuaranteeNotImplementedError)


class TestPolynomialFeaturesGuarantees(_EncoderTestCase):
    @pytest.mark.parametrize(
        ("arguments", "keywords"),
        [("", dict()), ("degree=(2, 3), include_bias=False", dict(degree=(2, 3), include_bias=False))],
    )
    def test_names_the_monomials(self, arguments: str, keywords: dict) -> None:
        self._walk(
            f"""
            frame = data[["x1", "x2"]]
            transformer = sklearn.preprocessing.PolynomialFeatures({arguments})
            X = transformer.fit_transform(frame)
            y = labels["y"]
            """,
            data=_NUMERIC,
        )
        frame = load(_NUMERIC)[["x1", "x2"]]
        transformer = sklearn.preprocessing.PolynomialFeatures(**keywords)
        expected = _frame(transformer.fit_transform(frame), transformer.get_feature_names_out().tolist())
        assert self.fit_property("X", "columns") == list(expected.columns)
        assert self.fit_property("X", "shape") == expected.shape
        for column in expected.columns:
            assert self.fit_property("X", "hasna", column) is False, column
            if " " in column:
                assert_not_derivable(lambda: self.fit_property("X", "nunique", column), guarantee_prefix="PF-0003")
            else:
                assert self.fit_property("X", "nunique", column) == expected[column].nunique(), column
        assert_not_derivable(lambda: self.fit_property("X", "spearman", "x1"), guarantee_prefix="PF-0004")


class TestEstimatorOutputGuarantees(_EncoderTestCase):
    def test_predict_proba_has_a_column_per_class(self) -> None:
        self._walk(
            """
            frame = data[["x1", "x2"]]
            classes = labels["y"]
            classifier = sklearn.linear_model.LogisticRegression()
            _ = classifier.fit(frame, classes)
            X = classifier.predict_proba(frame)
            y = labels["y"]
            """,
            data=_NUMERIC,
            labels=_MULTICLASS_LABELS,
        )
        class_count = load(_MULTICLASS_LABELS)["y"].nunique()
        assert self.fit_property("X", "columns") == list(range(class_count))
        assert self.fit_property("X", "shape") == (10000, class_count)
        assert self.fit_property("X", "hasna", 0) is False
        for property_name in ["nunique", "spearman"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, 0), guarantee_prefix="LOG-0003")

    def test_kmeans_labels(self) -> None:
        self._walk(
            """
            frame = data[["x1", "x2"]]
            clustering = sklearn.cluster.KMeans(n_clusters=3)
            X = clustering.fit_predict(frame)
            y = labels["y"]
            """,
            data=_NUMERIC,
        )
        assert self.fit_property("X", "columns") == [0]
        assert self.fit_property("X", "nunique", 0) == 3
        assert self.fit_property("X", "hasna", 0) is False
        assert self.fit_property("X", "shape") == (10000,)

    def test_kmeans_with_more_clusters_than_distinct_values_is_not_derivable(self) -> None:
        # The uniform features hold 21 distinct values each, fewer than 50 clusters.
        self._walk(
            """
            frame = data[["x1", "x2"]]
            clustering = sklearn.cluster.KMeans(n_clusters=50)
            X = clustering.fit_predict(frame)
            y = labels["y"]
            """,
            data=_NUMERIC,
        )
        assert_not_derivable(lambda: self.fit_property("X", "nunique", 0), guarantee_prefix="KM-0002")

    @pytest.mark.parametrize(
        ("estimator", "arguments", "expected_columns"),
        [
            ("decomposition.IncrementalPCA", "", ["incrementalpca0", "incrementalpca1", "incrementalpca2"]),
            ("decomposition.IncrementalPCA", "batch_size=2", ["incrementalpca0", "incrementalpca1"]),
            ("decomposition.IncrementalPCA", "n_components=1", ["incrementalpca0"]),
            ("decomposition.TruncatedSVD", "", ["truncatedsvd0", "truncatedsvd1"]),
            ("manifold.TSNE", "n_components=3", ["tsne0", "tsne1", "tsne2"]),
        ],
    )
    def test_components(self, estimator: str, arguments: str, expected_columns: list[str]) -> None:
        self._walk(
            f"""
            frame = data[["x1", "x2", "x3"]]
            reducer = sklearn.{estimator}({arguments})
            X = reducer.fit_transform(frame)
            y = labels["y"]
            """,
            data=_NUMERIC,
        )
        assert self.fit_property("X", "columns") == expected_columns
        assert self.fit_property("X", "shape") == (10000, len(expected_columns))
        assert self.fit_property("X", "hasna", expected_columns[0]) is False
        prefix = dict([("incrementalpca", "IPCA"), ("truncatedsvd", "TSVD"), ("tsne", "TSNE")])[expected_columns[0][:-1]]
        for property_name in ["nunique", "spearman"]:
            assert_not_derivable(
                lambda: self.fit_property("X", property_name, expected_columns[0]), guarantee_prefix=f"{prefix}-0002"
            )

    def test_incremental_pca_matches_scikit_learn(self) -> None:
        frame = load(_NUMERIC)[["x1", "x2", "x3"]]
        for keywords in [dict(), dict(batch_size=2)]:
            reducer = sklearn.decomposition.IncrementalPCA(**keywords).fit(frame)
            expected = reducer.get_feature_names_out().tolist()
            assert len(expected) == (3 if len(keywords) == 0 else 2), keywords


class TestTextGuarantees(_EncoderTestCase):
    @pytest.mark.parametrize(
        ("vectorizer", "arguments", "expected_columns"),
        [
            ("CountVectorizer", 'vocabulary=["small", "large"]', ["small", "large"]),
            ("TfidfVectorizer", 'vocabulary={"large": 1, "small": 0}', ["small", "large"]),
        ],
    )
    def test_fixed_vocabulary_gives_the_columns(self, vectorizer: str, arguments: str, expected_columns: list[str]) -> None:
        self._walk(f"""
            text = data["size"]
            vectorizer = sklearn.feature_extraction.text.{vectorizer}({arguments})
            _ = vectorizer.fit(text)
            X = vectorizer.transform(text)
            y = labels["y"]
            """)
        assert self.fit_property("X", "columns") == expected_columns
        assert self.fit_property("X", "column_count") == len(expected_columns)

    def test_learned_vocabulary_is_not_derivable(self) -> None:
        self._walk("""
            text = data["size"]
            vectorizer = sklearn.feature_extraction.text.TfidfVectorizer()
            X = vectorizer.fit_transform(text)
            y = labels["y"]
            """)
        assert_not_derivable(lambda: self.fit_property("X", "columns"), guarantee_prefix="VEC-0002")

    def test_tfidf_transformer_keeps_the_terms(self) -> None:
        self._walk("""
            text = data["size"]
            vectorizer = sklearn.feature_extraction.text.CountVectorizer(vocabulary=["small", "large"])
            counts = vectorizer.fit_transform(text)
            transformer = sklearn.feature_extraction.text.TfidfTransformer()
            X = transformer.fit_transform(counts)
            y = labels["y"]
            """)
        assert self.fit_property("X", "columns") == ["small", "large"]
        assert self.fit_property("X", "hasna", "small") is False
        for property_name in ["nunique", "spearman"]:
            assert_not_derivable(lambda: self.fit_property("X", property_name, "small"), guarantee_prefix="TFT-0003")
