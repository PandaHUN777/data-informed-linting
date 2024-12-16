from collections.abc import Mapping

from dille.checkers.api_contracts.sklearn_svc import sklearn_svm_SVC_fit
from dille.checkers.api_contracts.types import Contract


def get_supported_contracts() -> Mapping[str, Contract]:
    return __SUPPORTED


__SUPPORTED: Mapping[str, Contract] = {"sklearn.svm.SVC.fit": sklearn_svm_SVC_fit}
