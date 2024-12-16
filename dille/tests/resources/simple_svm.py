import sklearn.svm
import pandas

df = pandas.read_csv(r"./data/my_data.csv")
X = df[["x1", "x2", "x4"]]
df_labels = pandas.read_csv(r"./data/my_data_labels.csv")
y = df_labels[["y"]]
svc = sklearn.svm.SVC(kernel="linear")
svc.fit(X, y)
