"""
Stubs of scikit-learn endpoints that analyzed code uses but that have no guarantees yet. Each stub is tagged `not implemented`, which
the default configuration excludes, and raises a `GuaranteeNotImplementedError` for the properties it lists.
"""

from typing import NoReturn

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError


@guarantee(
    guarantee_id="SKS-0001",
    api_endpoint="sklearn.compose.ColumnTransformer.fit_transform",
    applies_to=("columns", "row_count"),
    tags=("not implemented",),
)
def sklearn_compose_columntransformer_fit_transform_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0002",
    api_endpoint="sklearn.compose.ColumnTransformer.transform",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_compose_columntransformer_transform_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0003",
    api_endpoint="sklearn.compose.make_column_transformer.fit_transform",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_compose_make_column_transformer_fit_transform_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0004",
    api_endpoint="sklearn.pipeline.Pipeline.fit_transform",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_pipeline_pipeline_fit_transform_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0005",
    api_endpoint="sklearn.pipeline.Pipeline.fit_transform.drop",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_pipeline_pipeline_fit_transform_drop_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0006",
    api_endpoint="sklearn.pipeline.FeatureUnion.fit_transform",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_pipeline_featureunion_fit_transform_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0007",
    api_endpoint="sklearn.pipeline.FeatureUnion.transform",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_pipeline_featureunion_transform_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0008",
    api_endpoint="sklearn.model_selection.GridSearchCV.best_estimator_.named_steps.get_support",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_model_selection_gridsearchcv_best_estimator_named_steps_get_support_stub(
    context: GuaranteeCalculationContext,
) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0009",
    api_endpoint="sklearn.datasets.load_iris",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_datasets_load_iris_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0010",
    api_endpoint="sklearn.datasets.make_classification",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_datasets_make_classification_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0011",
    api_endpoint="sklearn.datasets.load_breast_cancer",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_datasets_load_breast_cancer_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0012",
    api_endpoint="sklearn.datasets.make_moons",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_datasets_make_moons_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0013",
    api_endpoint="sklearn.datasets.fetch_openml",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_datasets_fetch_openml_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0014",
    api_endpoint="sklearn.datasets.load_wine",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_datasets_load_wine_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0015",
    api_endpoint="sklearn.datasets.make_circles",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_datasets_make_circles_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()


@guarantee(
    guarantee_id="SKS-0016",
    api_endpoint="sklearn.datasets.make_blobs",
    applies_to=("columns",),
    tags=("not implemented",),
)
def sklearn_datasets_make_blobs_stub(context: GuaranteeCalculationContext) -> NoReturn:
    raise GuaranteeNotImplementedError()
