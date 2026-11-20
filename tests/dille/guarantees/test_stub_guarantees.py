"""
Registry invariants of the stub guarantees, which record out-of-scope endpoints that analyzed code uses. Stubs are
tagged `not implemented`, which the default configuration excludes, so they never affect an analysis by default.
"""

import importlib.util
import inspect

import pytest

from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.guarantees.guarantee import Guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.guarantee_registry import GuaranteeRegistry

_STUB_TAG = "not implemented"
_STUB_MODULE_SUFFIX = ".stubs"
_WILDCARD_PROPERTY = "*"
# Endpoints of builtins have no module to import.
_BUILTIN_ENDPOINTS = ("list",)
# Packages that are not installed in this project, which therefore must not get stubs.
_UNINSTALLED_PACKAGES = (
    "category_encoders",
    "tensorflow",
    "keras",
    "boruta",
    "prince",
    "impyute",
    "sentence_transformers",
    "ai_dhc_utils",
    "torch",
    "dask",
)


def _discover_guarantees() -> list[Guarantee]:
    registry = GuaranteeRegistry()
    registry.discover_package()
    guarantees = registry.all()
    return guarantees


_GUARANTEES = _discover_guarantees()
_STUBS = [
    entry
    for entry in _GUARANTEES
    if getattr(entry.calculator, "__wrapped__", entry.calculator).__module__.endswith(_STUB_MODULE_SUFFIX)
]


def test_discovers_stubs() -> None:
    # Guards the parametrized tests below against silently running zero cases.
    assert len(_STUBS) > 0


@pytest.mark.parametrize("stub", _STUBS, ids=lambda stub: stub.id)
def test_stub_is_tagged_and_lists_its_properties(stub: Guarantee) -> None:
    assert stub.tags == {_STUB_TAG}
    assert _WILDCARD_PROPERTY not in stub.applies_to
    assert stub.applies_not_to is None
    assert stub.precondition is None


@pytest.mark.parametrize("stub", _STUBS, ids=lambda stub: stub.id)
def test_stub_raises_not_implemented(stub: Guarantee) -> None:
    calculator = stub.calculator.__wrapped__
    assert inspect.getdoc(calculator) is None
    with pytest.raises(GuaranteeNotImplementedError):
        calculator(None)


@pytest.mark.parametrize("stub", _STUBS, ids=lambda stub: stub.id)
def test_stub_targets_an_installed_package(stub: Guarantee) -> None:
    root = stub.api_endpoint.split(".")[0]
    assert root not in _UNINSTALLED_PACKAGES
    is_importable = stub.api_endpoint in _BUILTIN_ENDPOINTS or importlib.util.find_spec(root) is not None
    assert is_importable, stub.api_endpoint


def test_only_stubs_are_tagged_not_implemented() -> None:
    tagged = [entry.id for entry in _GUARANTEES if _STUB_TAG in entry.tags]
    assert sorted(tagged) == sorted(stub.id for stub in _STUBS)


def test_stubs_do_not_overlap_with_other_guarantees() -> None:
    """A stub must not address a property that another guarantee of its endpoint addresses, whatever its precondition."""
    stub_ids = {stub.id for stub in _STUBS}
    overlaps = list()
    for stub in _STUBS:
        for entry in _GUARANTEES:
            if entry.id in stub_ids or entry.api_endpoint != stub.api_endpoint:
                continue
            excluded = set(entry.applies_not_to or ())
            addresses_all = _WILDCARD_PROPERTY in entry.applies_to
            shared = [
                prop
                for prop in stub.applies_to
                if prop not in excluded and (addresses_all or prop in entry.applies_to)
            ]
            if len(shared) > 0:
                overlaps.append((stub.id, entry.id, shared))
    assert overlaps == list()


def test_stubs_are_excluded_by_default() -> None:
    config = DatasetApiConflictCheckerConfig()
    registry = GuaranteeRegistry()
    registry.discover_package()
    registry.prune(exclude_tags=config.guarantee_exclude_tags)
    remaining_ids = {entry.id for entry in registry.all()}
    assert _STUB_TAG in config.guarantee_exclude_tags
    assert remaining_ids.isdisjoint(stub.id for stub in _STUBS)
    # Pruning only removes the stubs.
    assert len(remaining_ids) == len(_GUARANTEES) - len(_STUBS)
