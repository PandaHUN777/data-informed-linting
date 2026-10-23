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
        "sklearn.model_selection.BaseShuffleSplit",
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
        "sklearn.model_selection.HalvingGridSearchCV",
        "sklearn.model_selection.HalvingRandomSearchCV",
    }
)

ILLEGAL_STATEFUL_TRANSFORMATIONS: Final[frozenset[str]] = frozenset(
    {
        'sklearn.feature_selection.SelectPercentile',
        'sklearn.model_selection.GridSearchCV',
        'sklearn.preprocessing.MinMaxScaler',
        'sklearn.preprocessing.QuantileTransformer',
        'sklearn.ensemble.StackingRegressor',
        'sklearn.cross_decomposition.PLSSVD',
        'sklearn.preprocessing.KBinsDiscretizer',
        'sklearn.manifold.LocallyLinearEmbedding',
        'sklearn.kernel_approximation.SkewedChi2Sampler',
        'sklearn.neighbors.NeighborhoodComponentsAnalysis',
        'sklearn.impute.IterativeImputer',
        'sklearn.ensemble.StackingClassifier',
        'sklearn.kernel_approximation.Nystroem',
        'sklearn.feature_selection.SelectFromModel',
        'sklearn.decomposition.DictionaryLearning',
        'sklearn.feature_selection.RFE',
        'sklearn.decomposition.NMF',
        'sklearn.neighbors.KNeighborsTransformer',
        'sklearn.preprocessing.TargetEncoder',
        'sklearn.feature_extraction.text.TfidfTransformer',
        'sklearn.preprocessing.SplineTransformer',
        'sklearn.decomposition.MiniBatchNMF',
        'sklearn.random_projection.GaussianRandomProjection',
        'sklearn.decomposition.KernelPCA',
        'sklearn.feature_selection.SelectFpr',
        'sklearn.preprocessing.StandardScaler',
        'sklearn.feature_extraction.text.CountVectorizer',
        'sklearn.decomposition.MiniBatchDictionaryLearning',
        'sklearn.preprocessing.RobustScaler',
        'sklearn.preprocessing.MaxAbsScaler',
        'sklearn.cluster.MiniBatchKMeans',
        'sklearn.cluster.KMeans',
        'sklearn.model_selection.RandomizedSearchCV',
        'sklearn.cluster.FeatureAgglomeration',
        'sklearn.ensemble.VotingRegressor',
        'sklearn.manifold.Isomap',
        'sklearn.feature_extraction.text.TfidfVectorizer',
        'sklearn.random_projection.SparseRandomProjection',
        'sklearn.feature_selection.SequentialFeatureSelector',
        'sklearn.feature_selection.SelectFwe',
        'sklearn.feature_selection.VarianceThreshold',
        'sklearn.decomposition.TruncatedSVD',
        'sklearn.feature_selection.SelectKBest',
        'sklearn.ensemble.RandomTreesEmbedding',
        'sklearn.feature_selection.GenericUnivariateSelect',
        'sklearn.kernel_approximation.AdditiveChi2Sampler',
        'sklearn.decomposition.SparsePCA',
        'sklearn.ensemble.RandomTreesEmbedding',
        'sklearn.isotonic.IsotonicRegression',
        'sklearn.impute.SimpleImputer',
        'sklearn.decomposition.MiniBatchSparsePCA',
        'sklearn.decomposition.LatentDirichletAllocation',
        'sklearn.decomposition.PCA',
        'sklearn.impute.KNNImputer',
        'sklearn.preprocessing.PowerTransformer',
        'sklearn.decomposition.FactorAnalysis',
        'sklearn.preprocessing.Normalizer',
        'sklearn.feature_selection.RFECV',
        'sklearn.feature_selection.SelectFdr',
        'sklearn.cross_decomposition.PLSRegression',
        'sklearn.kernel_approximation.RBFSampler',
        'sklearn.decomposition.FastICA',
        'sklearn.neighbors.RadiusNeighborsTransformer',
        'sklearn.ensemble.VotingClassifier',
        'sklearn.impute.MissingIndicator',
        'sklearn.cross_decomposition.PLSCanonical',
        'sklearn.decomposition.IncrementalPCA'
    }
)


__illegal_stateful_transformation_endpoints = {f'{prefix}.fit' for prefix in ILLEGAL_STATEFUL_TRANSFORMATIONS}
__illegal_stateful_transformation_endpoints.update(f'{prefix}.fit_transform' for prefix in ILLEGAL_STATEFUL_TRANSFORMATIONS)
ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS: Final[frozenset[str]] = frozenset(__illegal_stateful_transformation_endpoints)
