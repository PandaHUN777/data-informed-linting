import astroid

from dille.astroid_tools.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from tests.util.checker_test_case_with_args import DilleCheckerTestCase


class TestConstantHelper(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    # TODO: Enable this again when `test_get_constant_from_name_after_augassign` is reimplemented.
    # def setup_method(self):
    # HACK: you should just inherit this thing, but multiple inheritance doesn't work.
    # self.utest_testcase = unittest.TestCase()
    # return super().setup_method()

    def test_get_constant_from_name_simple(self):
        source = """
import sklearn.svm
my_kernel = 'linear'
svc = sklearn.svm.SVC(kernel=my_kernel)
"""
        tree = astroid.parse(source)
        self.walk(tree)

        call = tree.body[2].value
        kwargs = build_enriched_kwargs_from_call(call, self.checker._state)
        const = kwargs.get_const("kernel")

        assert const == "linear"

    def test_get_constant_from_name_after_reassign(self):
        source = """
import sklearn.svm
my_kernel = 'linear'
my_kernel = 'poly'
svc = sklearn.svm.SVC(kernel=my_kernel)
"""
        tree = astroid.parse(source)
        self.walk(tree)

        call = tree.body[3].value
        kwargs = build_enriched_kwargs_from_call(call, self.checker._state)
        const = kwargs.get_const("kernel")

        assert const == "poly"

    def test_node_kwarg_resolver_caches_call_kwargs_by_default_mode(self):
        source = """
import sklearn.svm
svc = sklearn.svm.SVC()
"""
        tree = astroid.parse(source)
        self.walk(tree)

        call = tree.body[1].value
        resolver = self.checker._state.node_kwarg_resolver
        kwargs_with_defaults = resolver.get(call)
        cached_kwargs_with_defaults = resolver.get(call)
        kwargs_without_defaults = resolver.get(call, set_defaults=False)

        assert kwargs_with_defaults is cached_kwargs_with_defaults
        assert kwargs_with_defaults is not kwargs_without_defaults

    def test_node_kwarg_resolver_builds_subscript_kwargs(self):
        source = """
import pandas as pd
df = pd.DataFrame()
value = df["column"]
"""
        tree = astroid.parse(source)
        self.walk(tree)

        subscript = tree.body[2].value
        resolver = self.checker._state.node_kwarg_resolver
        kwargs = resolver.get(subscript)

        assert kwargs.get_node("self") is subscript.value
        assert kwargs.get_node("slice") is subscript.slice


# TODO: This should raise the below error, but doesn't currently, as augmentation
# assignments are not traced in the datatracer, so it just skips them entirely.
#     def test_get_constant_from_name_after_augassign(self):
#         source = """
# import sklearn.svm
# my_kernel = 'lin'
# my_kernel += 'ear'
# svc = sklearn.svm.SVC(kernel=my_kernel)
# """
#         tree = astroid.parse(source)
#         self.walk(tree)

#         dt: DataTracer = self.checker._data_tracer
#         call = tree.body[2].value
#         kwargs = extract_call_arguments_from_node(call, dt)

#         with self.utest_testcase.assertRaises(DilleNotImplementedError):
#             _ = kwargs.get_const('kernel')
