"""
Guarantees calculate the properties of the output of an API call from the properties of its inputs.

Column labels: the `columns` property is how Dille references the columns of a dataset, and it follows the DataFrame
convention of a list of labels, whatever the container type. A NumPy array carries the labels it would have as a
DataFrame: NumPy operations inherit their inputs' labels by position, and scikit-learn transformers report the labels
of `get_feature_names_out()` (e.g., `pca0`, `pca1`, ... for PCA). These labels keep every column traceable to the
root dataset, so guarantees work with the `columns` their inputs report rather than with the labels pandas would
assign (e.g., `pandas.DataFrame(array)` would label the columns `0..n-1`). The `is_nd_array` property tells whether a
value is a NumPy array, for the few operations that treat arrays and DataFrames differently.
"""
