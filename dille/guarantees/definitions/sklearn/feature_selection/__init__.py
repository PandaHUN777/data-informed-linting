"""
Guarantees of the scikit-learn feature selectors.

Design decision (feature selection): selecting features propagates the full set of input columns and all of their
statistics, as if nothing was selected, even though this does not hold at runtime. Any combination of the features can
be forwarded, so if any feature has a problem (e.g., missing data or a strong correlation), the trained classifier is
at risk. The structure is the exception: `column_count` and `shape` follow from the input's `row_count` and
`column_count` and from the explicit number of features to select (`k`, `n_features_to_select`, or `max_features`), and
never from `columns`. Consequently, `len(columns)` can differ from `column_count`. Computed arguments (e.g., derived
from the data) are not resolved yet and raise a `NotImplementedError`.
"""
