"""Immutable, unordered sklearn endpoint sets used by evaluator defaults."""

from typing import Final

CROSS_VALIDATION_ENDPOINTS: Final[frozenset[str]] = frozenset(
    {
        "sklearn.model_selection.cross_val_score",
        "sklearn.model_selection.cross_validate",
        "sklearn.model_selection.cross_val_predict",
        "sklearn.model_selection.learning_curve",
        "sklearn.model_selection.validation_curve",
        "sklearn.model_selection.permutation_test_score",
    }
)

CROSS_VALIDATION_SPLITTER_ENDPOINTS: Final[frozenset[str]] = frozenset(
    {
        "sklearn.model_selection.KFold",
        "sklearn.model_selection.ShuffleSplit",
        "sklearn.model_selection.StratifiedKFold",
        "sklearn.model_selection.StratifiedShuffleSplit",
        "sklearn.model_selection.GroupKFold",
        "sklearn.model_selection.GroupShuffleSplit",
        "sklearn.model_selection.StratifiedGroupKFold",
        "sklearn.model_selection.LeaveOneOut",
        "sklearn.model_selection.LeavePOut",
        "sklearn.model_selection.LeaveOneGroupOut",
        "sklearn.model_selection.LeavePGroupsOut",
        "sklearn.model_selection.TimeSeriesSplit",
        "sklearn.model_selection.PredefinedSplit",
        "sklearn.model_selection.RepeatedKFold",
        "sklearn.model_selection.RepeatedStratifiedKFold",
    }
)

GRID_SEARCH_ENDPOINTS: Final[frozenset[str]] = frozenset(
    {
        "sklearn.model_selection.GridSearchCV",
        "sklearn.model_selection.RandomizedSearchCV",
    }
)

ILLEGAL_STATEFUL_TRANSFORMATIONS: Final[frozenset[str]] = frozenset(
    {
        "sklearn.compose.ColumnTransformer.fit",
        "sklearn.compose.ColumnTransformer.fit_transform",
        "sklearn.decomposition.DictionaryLearning.fit",
        "sklearn.decomposition.DictionaryLearning.fit_transform",
        "sklearn.decomposition.FactorAnalysis.fit",
        "sklearn.decomposition.FactorAnalysis.fit_transform",
        "sklearn.decomposition.FastICA.fit",
        "sklearn.decomposition.FastICA.fit_transform",
        "sklearn.decomposition.IncrementalPCA.fit",
        "sklearn.decomposition.IncrementalPCA.fit_transform",
        "sklearn.decomposition.KernelPCA.fit",
        "sklearn.decomposition.KernelPCA.fit_transform",
        "sklearn.decomposition.LatentDirichletAllocation.fit",
        "sklearn.decomposition.LatentDirichletAllocation.fit_transform",
        "sklearn.decomposition.MiniBatchDictionaryLearning.fit",
        "sklearn.decomposition.MiniBatchDictionaryLearning.fit_transform",
        "sklearn.decomposition.NMF.fit",
        "sklearn.decomposition.NMF.fit_transform",
        "sklearn.decomposition.PCA.fit",
        "sklearn.decomposition.PCA.fit_transform",
        "sklearn.decomposition.SparsePCA.fit",
        "sklearn.decomposition.SparsePCA.fit_transform",
        "sklearn.decomposition.TruncatedSVD.fit",
        "sklearn.decomposition.TruncatedSVD.fit_transform",
        "sklearn.feature_selection.SelectKBest.fit",
        "sklearn.feature_selection.SelectKBest.fit_transform",
        "sklearn.feature_selection.SelectPercentile.fit",
        "sklearn.feature_selection.SelectPercentile.fit_transform",
        "sklearn.feature_selection.VarianceThreshold.fit",
        "sklearn.feature_selection.VarianceThreshold.fit_transform",
        "sklearn.impute.IterativeImputer.fit",
        "sklearn.impute.IterativeImputer.fit_transform",
        "sklearn.impute.KNNImputer.fit",
        "sklearn.impute.KNNImputer.fit_transform",
        "sklearn.impute.SimpleImputer.fit",
        "sklearn.impute.SimpleImputer.fit_transform",
        "sklearn.preprocessing.MaxAbsScaler.fit",
        "sklearn.preprocessing.MaxAbsScaler.fit_transform",
        "sklearn.preprocessing.KBinsDiscretizer.fit",
        "sklearn.preprocessing.KBinsDiscretizer.fit_transform",
        "sklearn.preprocessing.MinMaxScaler.fit",
        "sklearn.preprocessing.MinMaxScaler.fit_transform",
        "sklearn.preprocessing.Normalizer.fit",
        "sklearn.preprocessing.Normalizer.fit_transform",
        "sklearn.preprocessing.OneHotEncoder.fit",
        "sklearn.preprocessing.OneHotEncoder.fit_transform",
        "sklearn.preprocessing.OrdinalEncoder.fit",
        "sklearn.preprocessing.OrdinalEncoder.fit_transform",
        "sklearn.preprocessing.PowerTransformer.fit",
        "sklearn.preprocessing.PowerTransformer.fit_transform",
        "sklearn.preprocessing.QuantileTransformer.fit",
        "sklearn.preprocessing.QuantileTransformer.fit_transform",
        "sklearn.preprocessing.RobustScaler.fit",
        "sklearn.preprocessing.RobustScaler.fit_transform",
        "sklearn.preprocessing.StandardScaler.fit",
        "sklearn.preprocessing.StandardScaler.fit_transform",
        "sklearn.preprocessing.SplineTransformer.fit",
        "sklearn.preprocessing.SplineTransformer.fit_transform",
    }
)
