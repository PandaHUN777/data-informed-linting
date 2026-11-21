"""
Guarantees of the row-sampling utilities of scikit-learn (`resample` and `shuffle`). Both return one output per input
array (or the array itself for a single input), so `output_idx` tells which input a result corresponds to.

Design decision (sampling): sampling rows propagates all columns and their statistics as if nothing was sampled, even
though this does not hold at runtime. A subsample may contain any value of its input (including its missing values),
so the classifier remains at risk (the same reasoning as TTS-0001 for `train_test_split`). The structure is the
exception: `row_count` and `shape` follow from the input's structure and the explicit `n_samples` only, never from
`columns`. Consequently, `nunique` can exceed `row_count`.
"""
