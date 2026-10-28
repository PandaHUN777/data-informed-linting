"""Imports the standard library of rules."""

from dille.rules.definitions.pandas.fillna import *
from dille.rules.definitions.pandas.get_dummies import *
from dille.rules.definitions.pandas.to_numeric import *

from dille.rules.definitions.sklearn.ensemble.ExtraTreesClassifier import *
from dille.rules.definitions.sklearn.ensemble.RandomForestClassifier import *
from dille.rules.definitions.sklearn.linear_model.LogisticRegression import *
from dille.rules.definitions.sklearn.model_selection.train_test_split import *
from dille.rules.definitions.sklearn.naive_bayes.GaussianNB import *
from dille.rules.definitions.sklearn.neighbors.KNeighborsClassifier import *
from dille.rules.definitions.sklearn.preprocessing.LabelEncoder import *
from dille.rules.definitions.sklearn.preprocessing.MinMaxScaler import *
from dille.rules.definitions.sklearn.preprocessing.StandardScaler import *
from dille.rules.definitions.sklearn.svm.SVC import *
from dille.rules.definitions.sklearn.tree.DecisionTreeClassifier import *
from dille.rules.definitions.sklearn.tree.DecisionTreeRegressor import *
