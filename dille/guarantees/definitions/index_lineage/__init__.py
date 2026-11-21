"""
Guarantees of the `index_lineage` and `index_name` properties, which describe the row labels of frames and how they
relate to the row labels of other frames (see `dille.guarantees.calculators.index_lineage`). Operations that are not
covered here have unknown labels, as the property resolution fails for them.

Every module groups operations by how they treat the labels: they create new labels (`sources`), keep or select them
(`pandas_methods`, `pandas_functions`, `subscript`), or align them (`alignment`); the remaining modules cover the
operations of other libraries.
"""
