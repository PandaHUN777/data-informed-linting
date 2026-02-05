from tests.util.checker_test_case_with_args import CheckerTestCaseWithArgs
import astroid
from dille.dataset_api_conflict_checker import DatasetApiConflictChecker, DatasetApiConflictCheckerConfig

SCRIPT = """import dil_auxiliary
import numpy
import pandas
import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        _dil_cae_0 = os.path.join(dirname, filename)
        print(_dil_cae_0)
import pandas
_dil_cae_1 = '/home/jovyan/dil-experimentation/data/sample/general_sample/yuhangli6324__price-range/Train_Data.csv'
train_data = pandas.read_csv(_dil_cae_1)
_dil_cae_2 = '/home/jovyan/dil-experimentation/data/sample/general_sample/yuhangli6324__price-range/Test_Data.csv'
test_data = pandas.read_csv(_dil_cae_2)
train_data.head()
_dil_cae_3 = train_data.columns
print(_dil_cae_3)
train_data['total cost'] = (train_data['unit price of residence space'] *
    train_data['residence space'] + train_data[
    'unit price of building space'] * train_data['building space']
    ) * train_data['exchange rate']
_dil_cs_14 = train_data['total cost']
train_data['total cost'] = _dil_cs_14.round()
train_data.head()
_dil_cae_4 = ['unit price of residence space', 'unit price of building space']
_dil_cae_5 = 1
train_data = train_data.drop(_dil_cae_4, axis=_dil_cae_5)
train_data.head()
import numpy
price_ranges = [(0, 300000), (300000, 500000), (500000, 700000), (700000,
    float('inf'))]
_dil_cs_23 = train_data['total cost']
train_data['price range'] = _dil_cs_23.apply(dil_auxiliary.assign_price_range)
train_data.head()
_dil_sdf_df_0 = train_data
_dil_sdf_column_1 = 'zip code'
_dil_sdf_prefix_2 = 'zip'
_dil_sdf_df_0 = _dil_sdf_df_0.copy()
_dil_cae_6 = _dil_sdf_df_0[_dil_sdf_column_1]
dummies = pandas.get_dummies(_dil_cae_6, prefix=_dil_sdf_prefix_2)
_dil_cae_7 = [_dil_sdf_df_0, dummies]
_dil_cae_8 = 1
_dil_sdf_df_0 = pandas.concat(_dil_cae_7, axis=_dil_cae_8)
_dil_cae_9 = 1
_dil_sdf_df_0 = _dil_sdf_df_0.drop(_dil_sdf_column_1, axis=_dil_cae_9)
_dil_sdf_return_3 = _dil_sdf_df_0
train_data = _dil_sdf_return_3
_dil_sdf_df_4 = test_data
_dil_sdf_column_5 = 'zip code'
_dil_sdf_prefix_6 = 'zip'
_dil_sdf_df_4 = _dil_sdf_df_4.copy()
_dil_cae_10 = _dil_sdf_df_4[_dil_sdf_column_5]
dummies = pandas.get_dummies(_dil_cae_10, prefix=_dil_sdf_prefix_6)
_dil_cae_11 = [_dil_sdf_df_4, dummies]
_dil_cae_12 = 1
_dil_sdf_df_4 = pandas.concat(_dil_cae_11, axis=_dil_cae_12)
_dil_cae_13 = 1
_dil_sdf_df_4 = _dil_sdf_df_4.drop(_dil_sdf_column_5, axis=_dil_cae_13)
_dil_sdf_return_7 = _dil_sdf_df_4
test_data = _dil_sdf_return_7
_dil_sdf_df_8 = train_data
_dil_sdf_column_9 = 'city'
_dil_sdf_prefix_10 = 'city'
_dil_sdf_df_8 = _dil_sdf_df_8.copy()
_dil_cae_14 = _dil_sdf_df_8[_dil_sdf_column_9]
dummies = pandas.get_dummies(_dil_cae_14, prefix=_dil_sdf_prefix_10)
_dil_cae_15 = [_dil_sdf_df_8, dummies]
_dil_cae_16 = 1
_dil_sdf_df_8 = pandas.concat(_dil_cae_15, axis=_dil_cae_16)
_dil_cae_17 = 1
_dil_sdf_df_8 = _dil_sdf_df_8.drop(_dil_sdf_column_9, axis=_dil_cae_17)
_dil_sdf_return_11 = _dil_sdf_df_8
train_data = _dil_sdf_return_11
_dil_sdf_df_12 = test_data
_dil_sdf_column_13 = 'city'
_dil_sdf_prefix_14 = 'city'
_dil_sdf_df_12 = _dil_sdf_df_12.copy()
_dil_cae_18 = _dil_sdf_df_12[_dil_sdf_column_13]
dummies = pandas.get_dummies(_dil_cae_18, prefix=_dil_sdf_prefix_14)
_dil_cae_19 = [_dil_sdf_df_12, dummies]
_dil_cae_20 = 1
_dil_sdf_df_12 = pandas.concat(_dil_cae_19, axis=_dil_cae_20)
_dil_cae_21 = 1
_dil_sdf_df_12 = _dil_sdf_df_12.drop(_dil_sdf_column_13, axis=_dil_cae_21)
_dil_sdf_return_15 = _dil_sdf_df_12
test_data = _dil_sdf_return_15
import sklearn.preprocessing
_dil_cae_22 = [train_data, test_data]
combined_data = pandas.concat(_dil_cae_22)
encoder = sklearn.preprocessing.LabelEncoder()
_dil_cae_23 = combined_data['district']
encoder.fit(_dil_cae_23)
_dil_cae_24 = train_data['district']
train_data['district'] = encoder.transform(_dil_cae_24)
_dil_cae_25 = test_data['district']
test_data['district'] = encoder.transform(_dil_cae_25)
train_data.head()
_dil_cae_26 = ['total cost', 'price range', 'date', 'region', 'exchange rate']
_dil_cae_27 = 1
X_train = train_data.drop(_dil_cae_26, axis=_dil_cae_27)
y_train = train_data['total cost']
import sklearn.model_selection
_dil_cae_28 = 0.2
_dil_cae_29 = 42
X_train, X_val, y_train, y_val = sklearn.model_selection.train_test_split(
    X_train, y_train, test_size=_dil_cae_28, random_state=_dil_cae_29)
import sklearn.ensemble
_dil_cae_30 = 100
_dil_cae_31 = 20
_dil_cae_32 = 42
model = sklearn.ensemble.RandomForestClassifier(n_estimators=_dil_cae_30,
    max_depth=_dil_cae_31, random_state=_dil_cae_32)
model.fit(X_train, y_train)
import sklearn.metrics
y_pred = model.predict(X_val)
_dil_sdf_total_cost_16 = y_pred
price_ranges = [(0, 300000), (300000, 500000), (500000, 700000), (700000,
    float('inf'))]
_dil_cae_33 = len(_dil_sdf_total_cost_16)
predicted_price_ranges = numpy.zeros(_dil_cae_33)
for i in range(len(_dil_sdf_total_cost_16)):
    for j in range(len(price_ranges)):
        if _dil_sdf_total_cost_16[i] >= price_ranges[j][0
            ] and _dil_sdf_total_cost_16[i] < price_ranges[j][1]:
            predicted_price_ranges[i] = j + 1
            break
_dil_sdf_return_17 = predicted_price_ranges.astype(int)
y_pred = _dil_sdf_return_17
y_val = y_val.apply(dil_auxiliary.assign_price_range)
y_val = y_val.values
_dil_cs_108 = numpy.round(y_pred)
y_pred = _dil_cs_108.astype(int)
accuracy = sklearn.metrics.accuracy_score(y_val, y_pred)
_dil_cae_34 = 'weighted'
recall = sklearn.metrics.recall_score(y_val, y_pred, average=_dil_cae_34)
_dil_cae_35 = 'weighted'
precision = sklearn.metrics.precision_score(y_val, y_pred, average=_dil_cae_35)
_dil_cae_36 = 'weighted'
f1 = sklearn.metrics.f1_score(y_val, y_pred, average=_dil_cae_36)
_dil_cae_37 = 'Accuracy:'
print(_dil_cae_37, accuracy)
_dil_cae_38 = 'Recall:'
print(_dil_cae_38, recall)
_dil_cae_39 = 'Precision:'
print(_dil_cae_39, precision)
_dil_cae_40 = 'F1-score:'
print(_dil_cae_40, f1)
_dil_cae_41 = 'y_pred:'
print(_dil_cae_41, y_pred)
_dil_cae_42 = 'y_val:'
print(_dil_cae_42, y_val)
"""


class TestExternalScript(CheckerTestCaseWithArgs):
    """Utility test case that allows you to run the linter with a specific external script."""

    CHECKER_CLASS = DatasetApiConflictChecker
    CHECKER_KWARGS = {
        "config": DatasetApiConflictCheckerConfig(
            data_backend="complete_dataset",
            create_precomputed_files_on_close=True,
            global_precomputed_output_file_path=None,
        )
    }

    def test_extenal_script(self):
        body = astroid.parse(SCRIPT)
        self.walk(body)
