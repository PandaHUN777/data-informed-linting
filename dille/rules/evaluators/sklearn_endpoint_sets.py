"""Immutable sklearn endpoint sets and mappings used by evaluator defaults."""

from collections.abc import Mapping
from types import MappingProxyType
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


# The metric function mappings map each sklearn metric function to the parameter that receives the predictions
# being evaluated.
CLASSIFICATION_METRIC_FUNCTIONS: Final[Mapping[str, str]] = MappingProxyType(
    dict(
        accuracy_score="y_pred",
        adjusted_mutual_info_score="labels_pred",
        adjusted_rand_score="labels_pred",
        average_precision_score="y_score",
        balanced_accuracy_score="y_pred",
        brier_score_loss="y_proba",
        class_likelihood_ratios="y_pred",
        classification_report="y_pred",
        # TODO: `cohen_kappa_score(y1, y2)` is symmetric, so calls may pass the predictions as either argument. Like
        # `y_pred` in the other metrics, the second argument is assumed to hold them; calls that pass the predictions
        # as `y1` are therefore analysed with the true labels as predictions.
        cohen_kappa_score="y2",
        completeness_score="labels_pred",
        confusion_matrix="y_pred",
        d2_log_loss_score="y_pred",
        det_curve="y_score",
        f1_score="y_pred",
        fbeta_score="y_pred",
        fowlkes_mallows_score="labels_pred",
        hamming_loss="y_pred",
        hinge_loss="pred_decision",
        homogeneity_completeness_v_measure="labels_pred",
        homogeneity_score="labels_pred",
        jaccard_score="y_pred",
        log_loss="y_pred",
        matthews_corrcoef="y_pred",
        multilabel_confusion_matrix="y_pred",
        mutual_info_score="labels_pred",
        normalized_mutual_info_score="labels_pred",
        pair_confusion_matrix="labels_pred",
        precision_recall_curve="y_score",
        precision_recall_fscore_support="y_pred",
        precision_score="y_pred",
        rand_score="labels_pred",
        recall_score="y_pred",
        roc_auc_score="y_score",
        roc_curve="y_score",
        top_k_accuracy_score="y_score",
        v_measure_score="labels_pred",
        zero_one_loss="y_pred",
    )
)

REGRESSION_METRIC_FUNCTIONS: Final[Mapping[str, str]] = MappingProxyType(
    dict(
        d2_absolute_error_score="y_pred",
        d2_pinball_score="y_pred",
        d2_tweedie_score="y_pred",
        explained_variance_score="y_pred",
        max_error="y_pred",
        mean_absolute_error="y_pred",
        mean_absolute_percentage_error="y_pred",
        mean_gamma_deviance="y_pred",
        mean_pinball_loss="y_pred",
        mean_poisson_deviance="y_pred",
        mean_squared_error="y_pred",
        mean_squared_log_error="y_pred",
        mean_tweedie_deviance="y_pred",
        median_absolute_error="y_pred",
        r2_score="y_pred",
        root_mean_squared_error="y_pred",
        root_mean_squared_log_error="y_pred",
    )
)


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

__all_evaluation_metric_functions = dict(CLASSIFICATION_METRIC_FUNCTIONS)
__all_evaluation_metric_functions.update(REGRESSION_METRIC_FUNCTIONS)
ALL_EVALUATION_METRIC_FUNCTIONS: Final[Mapping[str, str]] = MappingProxyType(__all_evaluation_metric_functions)
ALL_SCORING_FUNCTIONS: Final[frozenset[str]] = frozenset(CLASSIFICATION_SCORING_FUNCTIONS | REGRESSION_SCORING_FUNCTIONS)
