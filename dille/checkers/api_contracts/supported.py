import astroid
from collections.abc import Mapping, Callable

from dille.checkers.data_context import DatasetTracker
from dille.checkers.api_contracts.sklearn_svc import sklearn_svm_SVC_fit

SUPPORTED: Mapping[str, Callable[[astroid.Call, DatasetTracker], bool]] = {
    'sklearn.svm.SVC.fit': sklearn_svm_SVC_fit
}
