"""Immutable sklearn endpoint sets and parameter names used by evaluator defaults."""

from typing import Final

CROSS_VALIDATION_ENDPOINTS: Final[frozenset[str]] = frozenset(
    {
        # These are called with the unfitted model as a param.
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
        # All of these use the `.split` method.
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
        # These use fit, predict, etc. methods
        "sklearn.model_selection.GridSearchCV",
        "sklearn.model_selection.RandomizedSearchCV",
        "sklearn.model_selection.HalvingGridSearchCV",
        "sklearn.model_selection.HalvingRandomSearchCV",
    }
)

ILLEGAL_STATEFUL_TRANSFORMATIONS: Final[frozenset[str]] = frozenset(
    {
        "sklearn.feature_selection.SelectPercentile",
        "sklearn.model_selection.GridSearchCV",
        "sklearn.preprocessing.MinMaxScaler",
        "sklearn.preprocessing.QuantileTransformer",
        "sklearn.ensemble.StackingRegressor",
        "sklearn.cross_decomposition.PLSSVD",
        "sklearn.preprocessing.KBinsDiscretizer",
        "sklearn.manifold.LocallyLinearEmbedding",
        "sklearn.kernel_approximation.SkewedChi2Sampler",
        "sklearn.neighbors.NeighborhoodComponentsAnalysis",
        "sklearn.impute.IterativeImputer",
        "sklearn.ensemble.StackingClassifier",
        "sklearn.kernel_approximation.Nystroem",
        "sklearn.feature_selection.SelectFromModel",
        "sklearn.decomposition.DictionaryLearning",
        "sklearn.feature_selection.RFE",
        "sklearn.decomposition.NMF",
        "sklearn.neighbors.KNeighborsTransformer",
        "sklearn.preprocessing.TargetEncoder",
        "sklearn.feature_extraction.text.TfidfTransformer",
        "sklearn.preprocessing.SplineTransformer",
        "sklearn.decomposition.MiniBatchNMF",
        "sklearn.random_projection.GaussianRandomProjection",
        "sklearn.decomposition.KernelPCA",
        "sklearn.feature_selection.SelectFpr",
        "sklearn.preprocessing.StandardScaler",
        "sklearn.feature_extraction.text.CountVectorizer",
        "sklearn.decomposition.MiniBatchDictionaryLearning",
        "sklearn.preprocessing.RobustScaler",
        "sklearn.preprocessing.MaxAbsScaler",
        "sklearn.cluster.MiniBatchKMeans",
        "sklearn.cluster.KMeans",
        "sklearn.model_selection.RandomizedSearchCV",
        "sklearn.cluster.FeatureAgglomeration",
        "sklearn.ensemble.VotingRegressor",
        "sklearn.manifold.Isomap",
        "sklearn.feature_extraction.text.TfidfVectorizer",
        "sklearn.random_projection.SparseRandomProjection",
        "sklearn.feature_selection.SequentialFeatureSelector",
        "sklearn.feature_selection.SelectFwe",
        "sklearn.feature_selection.VarianceThreshold",
        "sklearn.decomposition.TruncatedSVD",
        "sklearn.feature_selection.SelectKBest",
        "sklearn.ensemble.RandomTreesEmbedding",
        "sklearn.feature_selection.GenericUnivariateSelect",
        "sklearn.kernel_approximation.AdditiveChi2Sampler",
        "sklearn.decomposition.SparsePCA",
        "sklearn.ensemble.RandomTreesEmbedding",
        "sklearn.isotonic.IsotonicRegression",
        "sklearn.impute.SimpleImputer",
        "sklearn.decomposition.MiniBatchSparsePCA",
        "sklearn.decomposition.LatentDirichletAllocation",
        "sklearn.decomposition.PCA",
        "sklearn.impute.KNNImputer",
        "sklearn.preprocessing.PowerTransformer",
        "sklearn.decomposition.FactorAnalysis",
        "sklearn.preprocessing.Normalizer",
        "sklearn.feature_selection.RFECV",
        "sklearn.feature_selection.SelectFdr",
        "sklearn.cross_decomposition.PLSRegression",
        "sklearn.kernel_approximation.RBFSampler",
        "sklearn.decomposition.FastICA",
        "sklearn.neighbors.RadiusNeighborsTransformer",
        "sklearn.ensemble.VotingClassifier",
        "sklearn.impute.MissingIndicator",
        "sklearn.cross_decomposition.PLSCanonical",
        "sklearn.decomposition.IncrementalPCA",
    }
)


__illegal_stateful_transformation_endpoints = {f"{prefix}.fit" for prefix in ILLEGAL_STATEFUL_TRANSFORMATIONS}
__illegal_stateful_transformation_endpoints.update(f"{prefix}.fit_transform" for prefix in ILLEGAL_STATEFUL_TRANSFORMATIONS)
ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS: Final[frozenset[str]] = frozenset(__illegal_stateful_transformation_endpoints)


CLASSIFICATION_METRIC_FUNCTIONS: Final[frozenset[str]] = frozenset(
    {
        "accuracy_score",
        "adjusted_mutual_info_score",
        "adjusted_rand_score",
        "average_precision_score",
        "balanced_accuracy_score",
        "brier_score_loss",
        "class_likelihood_ratios",
        "classification_report",
        "cohen_kappa_score",
        "completeness_score",
        "confusion_matrix",
        "d2_log_loss_score",
        "det_curve",
        "f1_score",
        "fbeta_score",
        "fowlkes_mallows_score",
        "hamming_loss",
        "hinge_loss",
        "homogeneity_completeness_v_measure",
        "homogeneity_score",
        "jaccard_score",
        "log_loss",
        "matthews_corrcoef",
        "multilabel_confusion_matrix",
        "mutual_info_score",
        "normalized_mutual_info_score",
        "pair_confusion_matrix",
        "precision_recall_curve",
        "precision_recall_fscore_support",
        "precision_score",
        "rand_score",
        "recall_score",
        "roc_auc_score",
        "roc_curve",
        "top_k_accuracy_score",
        "v_measure_score",
        "zero_one_loss",
    }
)

REGRESSION_METRIC_FUNCTIONS: Final[frozenset[str]] = frozenset(
    {
        "d2_absolute_error_score",
        "d2_pinball_score",
        "d2_tweedie_score",
        "explained_variance_score",
        "max_error",
        "mean_absolute_error",
        "mean_absolute_percentage_error",
        "mean_gamma_deviance",
        "mean_pinball_loss",
        "mean_poisson_deviance",
        "mean_squared_error",
        "mean_squared_log_error",
        "mean_tweedie_deviance",
        "median_absolute_error",
        "r2_score",
        "root_mean_squared_error",
        "root_mean_squared_log_error",
    }
)

# Parameter names under which sklearn metric functions receive the predictions being evaluated, in lookup order.
# `y2` covers `cohen_kappa_score(y1, y2)`. That metric is symmetric, so some calls pass the predictions as `y1`
# instead; `y2` then holds the true labels, and evaluators find no prediction where they expect one.
METRIC_PREDICTION_ARGUMENTS: Final[tuple[str, ...]] = ("y_pred", "y_score", "y_proba", "labels_pred", "pred_decision", "y2")


CLASSIFICATION_SCORING_FUNCTIONS: Final[frozenset[str]] = frozenset(
    {
        "accuracy",
        "adjusted_mutual_info_score",
        "adjusted_rand_score",
        "average_precision",
        "balanced_accuracy",
        "completeness_score",
        "f1",
        "f1_macro",
        "f1_micro",
        "f1_samples",
        "f1_weighted",
        "fowlkes_mallows_score",
        "homogeneity_score",
        "jaccard",
        "jaccard_macro",
        "jaccard_micro",
        "jaccard_samples",
        "jaccard_weighted",
        "matthews_corrcoef",
        "mutual_info_score",
        "neg_brier_score",
        "neg_log_loss",
        "neg_negative_likelihood_ratio",
        "normalized_mutual_info_score",
        "positive_likelihood_ratio",
        "precision",
        "precision_macro",
        "precision_micro",
        "precision_samples",
        "precision_weighted",
        "rand_score",
        "recall",
        "recall_macro",
        "recall_micro",
        "recall_samples",
        "recall_weighted",
        "roc_auc",
        "roc_auc_ovo",
        "roc_auc_ovo_weighted",
        "roc_auc_ovr",
        "roc_auc_ovr_weighted",
        "top_k_accuracy",
        "v_measure_score",
    }
)
REGRESSION_SCORING_FUNCTIONS: Final[frozenset[str]] = frozenset(
    {
        "d2_absolute_error_score",
        "explained_variance",
        "neg_max_error",
        "neg_mean_absolute_error",
        "neg_mean_absolute_percentage_error",
        "neg_mean_gamma_deviance",
        "neg_mean_poisson_deviance",
        "neg_mean_squared_error",
        "neg_mean_squared_log_error",
        "neg_median_absolute_error",
        "neg_root_mean_squared_error",
        "neg_root_mean_squared_log_error",
        "r2",
    }
)

ALL_EVALUATION_METRIC_FUNCTIONS: Final[frozenset[str]] = frozenset(
    CLASSIFICATION_METRIC_FUNCTIONS | REGRESSION_METRIC_FUNCTIONS
)
ALL_SCORING_FUNCTIONS: Final[frozenset[str]] = frozenset(CLASSIFICATION_SCORING_FUNCTIONS | REGRESSION_SCORING_FUNCTIONS)
