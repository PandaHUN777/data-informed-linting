"""Class which test ChainIndexingPandasChecker."""

import astroid
import pytest

from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.tracing.call_tracer import CallTracer, CallTracerException
from tests.util.checker_test_case_with_args import DilleCheckerTestCase


class TestCallTracer(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def setup_method(self):
        super().setup_method()

        self.script = """
        import pandas
        import sklearn.svm
        X = pandas.read_csv("features.csv")
        y = pandas.read_csv("labels.csv")
        X1 = pandas.read_csv("new_features.csv")
        svc = sklearn.svm.SVC()
        svc.fit(X, y)
        q = svc.predict(X1)
        """

        tree = astroid.parse(self.script)
        self.body = tree.body
        self.walk(tree)

    def test_assign_new_object(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        tracer = CallTracer(state=self.checker._state)
        tracer.add_trace(self.body[5])
        call = self.body[6].value
        trace = tracer.get_trace(call)
        assert trace is not None
        assert len(trace) == 1

    def test_assign_new_call(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        tracer = CallTracer(state=self.checker._state)
        con_call = self.body[5]
        tracer.add_trace(con_call)
        fit_call = self.body[6].value
        tracer.add_trace(fit_call)
        trace = tracer.get_trace(fit_call)
        assert len(trace) == 2

    def test_assign_new_call2(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        tracer = CallTracer(state=self.checker._state)
        con_call = self.body[5]
        tracer.add_trace(con_call)
        fit_call = self.body[6].value
        tracer.add_trace(fit_call)
        predict_call = self.body[7].value
        tracer.add_trace(predict_call)
        trace = tracer.get_trace(predict_call)
        assert len(trace) == 3

    def test_get_last_call_of_type(self):
        tracer = CallTracer(state=self.checker._state)
        con_call = self.body[5]
        tracer.add_trace(con_call)
        fit_call = self.body[6].value
        tracer.add_trace(fit_call)
        predict_call = self.body[7].value
        tracer.add_trace(predict_call)

        with pytest.raises(CallTracerException):
            call = tracer.get_last_call_of_type(predict_call, "sklearn.svm.SVC.predict")

        call = tracer.get_last_call_of_type(predict_call, "sklearn.svm.SVC.fit")
        assert call == fit_call

        call = tracer.get_last_call_of_type(predict_call, "sklearn.svm.SVC")
        assert call == con_call.value

    def test_get_constructor_of(self):
        tracer = CallTracer(state=self.checker._state)
        con_call = self.body[5]
        tracer.add_trace(con_call)
        fit_call = self.body[6].value
        tracer.add_trace(fit_call)
        predict_call = self.body[7].value
        tracer.add_trace(predict_call)
        call = tracer.get_constructor_of(predict_call)
        assert call == con_call.value
