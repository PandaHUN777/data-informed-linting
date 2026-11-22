"""
Guarantees of the `index_lineage` and `index_name` properties, which describe the index of frames and how it relates to
the indexes of other frames (see `dille.guarantees.calculators.index_lineage`). The index of an operation that is not
covered here is `Unknown`, as the property resolution fails for it.

Every module groups operations by how they treat the index: they create a new index (`sources`), keep or select it
(`pandas_methods`, `pandas_functions`, `subscript`), or align them (`alignment`); the remaining modules cover the
operations of other libraries.
"""
