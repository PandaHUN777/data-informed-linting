# Guarantee-suite expansion plan

## Scope and design constraints

This is a planning document only; it does not prescribe implementation changes
or new rules. The first iteration is limited to NumPy, pandas, and
scikit-learn, and to API calls that fit the current call-name resolution,
assignment tracing, and guarantee-calculation model. APIs that would require
substantial new lineage or composition infrastructure are identified as
follow-up work rather than presented as immediately implementable guarantees.

The plan deliberately targets guarantees that can improve the existing rule
suite. It does not propose a new rule suite. “Exact” below means exact under
the stated preconditions and with the current shadow-property representation;
otherwise the guarantee is marked as a bound, invariant, or conservative
fact.

## 1. Current state

### 1.1 Analysis architecture relevant to guarantees

The checker records assignment and call history, resolves canonical API
endpoints, follows data lineage, and asks the guarantee calculator for one
applicable guarantee when a rule requests a property. A guarantee is therefore
an operation-specific transfer function over the current shadow properties,
not a general runtime evaluator. The main integration points are:

- [Guarantee calculation context](dille/guarantees/calculator.py), which
  supplies the current node, requested property, output index, target column,
  arguments, and shared state.
- [Guarantee definitions](dille/guarantees/definitions/), which declare
  endpoint applicability and preconditions.
- [Shadow-property calculators](dille/guarantees/calculators/shadow_properties/),
  which calculate properties on loaded data and samples.
- [Pandas guarantee calculators](dille/guarantees/calculators/pandas.py), which
  contain operation-specific transfer logic.
- [Data rule evaluators](dille/rules/evaluators/data_/data.py), which consume
  properties such as `hasna`, `nunique`, `value_counts`, `spearman`, `shape`,
  `mean`, `std`, and `l2_norm`.

The current model is strongest for:

1. property inheritance and structural changes;
2. scalar, affine, and deterministic transformations with constant
   parameters; and
3. transformations whose result can be described from existing aggregate
   properties.

It is not currently a safe model for arbitrary row joins, group-wise
operations, arbitrary user functions, or transformations whose output
depends on untracked per-row or cross-column state.

### 1.2 Current property suite

The supported shadow properties are defined in
[basics.py](dille/guarantees/calculators/shadow_properties/properties/basics.py),
[other.py](dille/guarantees/calculators/shadow_properties/properties/other.py),
and [stats.py](dille/guarantees/calculators/shadow_properties/properties/stats.py).

| Category | Current properties |
|---|---|
| Structure | `columns`, `shape`, `row_count`, `column_count` |
| Type and missingness | `dtype`, `hasna`, `is_parseable_to_numeric` |
| Cardinality and frequencies | `nunique`, `unique`, `value_counts` |
| Point and aggregate statistics | `mean`, `median`, `q25`, `q75`, `std`, `variance`, `sum`, `min`, `max` |
| Correlation and multicollinearity | `pearson`, `spearman`, `kendall`, `vif` |
| Distribution and outlier statistics | `skew`, `kurtosis`, `shapiro`, `anderson`, `normaltest`, `max_z_score`, `max_mad_score` |
| Norms | `l2_norm` |

Important limitations are part of the current state:

- Correlations are calculated per target column against the source dataset,
  but the transfer layer cannot generally reconstruct them after arbitrary
  row-wise or cross-column transformations.
- There is no first-class property for finite/infinite values, duplicate
  rows, per-row norms, covariance, quantile maps, or a full distribution.
- `is_numeric` and `is_categorical` are used by existing guarantees and rules
  as derived dtype predicates, but are not registered shadow properties in the
  package.
- The shadow calculators operate on loaded/precomputed data. Their row counts
  are sample counts when sampling is enabled.

### 1.3 Current guarantee suite

The current definitions are concentrated in the following groups:

| Library/API group | Existing coverage |
|---|---|
| NumPy | `numpy.array` inherits all requested properties from `object`. |
| pandas structural access | DataFrame construction/read, column subscripting, and `copy`; `read_csv` uses shadow properties. |
| pandas missingness and selection | `DataFrame.fillna`, `dropna`, `drop`, and `to_numeric`; structure, missingness, selected statistics, and some correlation handling are covered. |
| pandas encoding | `get_dummies` has dtype, missingness, min/max, cardinality, shape, columns, mean, and a complete correlation guarantee only when `drop_first=False`; several other paths are stubs. |
| scikit-learn scaling | `StandardScaler` and `MinMaxScaler` cover dtype, structure, selected exact point statistics, norms, and some fitted/transform-time distinctions. |
| scikit-learn labels and splitting | `LabelEncoder.fit_transform` removes missingness and otherwise inherits properties; `train_test_split` maps output indices and computes row counts. |

The principal gaps in the existing definitions are:

- no NumPy array manipulation guarantees beyond construction;
- no pandas concatenation, sampling, type conversion, replacement, or
  deterministic reshaping guarantees;
- incomplete `fillna` transfer functions (`fillna_correlation` and
  `fillna_variance` currently raise `NotImplementedError`);
- incomplete `get_dummies` transfer functions for `drop_first=True` and for
  `l2_norm`, `std`, and `variance`;
- no scikit-learn imputation, encoding, robust scaling, feature expansion,
  dimensionality-reduction, or thresholding guarantees; and
- no explicit representation of conservative invariants or bounds, which
  makes “correlation is preserved” and “cardinality is at most *k*” harder to
  express than exact scalar results.

### 1.4 Current rule consumers that should drive prioritization

The current data rules request:

- `hasna` for missing-data checks;
- `columns`, `column_count`, `shape`, and `row_count` for matrix,
  dimensionality, feature-order, and train/evaluation compatibility checks;
- `nunique`, `unique`, and `value_counts` for cardinality, class balance,
  target uniqueness, and categorical-input checks;
- `dtype` and numeric/categorical derivations for estimator input checks;
- `spearman` (and, in the property suite, Pearson/Kendall) for feature
  correlation checks;
- `mean`, `variance`, `std`, and normality properties for distribution
  similarity and normality checks; and
- `min`, `max`, `q25`, `q75`, `max_mad_score`, and `l2_norm` for scaler
  sensitivity and outlier checks.

This set is the relevance filter for the proposal below.

### Property-impact convention

The tables identify principal properties, but implementation must account for
every property requested downstream. The complete per-guarantee checklist is
in [section 2.5](#25-complete-property-impact-ledger). Each entry distinguishes
properties that are:

- exactly transferred or calculated;
- changed but calculable;
- invariant under the operation;
- bounded or only conservatively known; or
- unknown and therefore unsafe to inherit.

An implementation must never silently inherit a property in the last
category. In particular, row sampling and synthetic sampling can preserve
columns and dtype while invalidating all value-derived statistics.

## 2. Proposed guarantee-suite extensions

### 2.1 NumPy

The existing NumPy support is only a transparent `numpy.array` wrapper.
These proposals assume statically identifiable arguments and constant axes or
shapes. They should not pretend to know per-column values when the operation
destroys the DataFrame schema.

| API endpoint(s) | Guarantee and affected properties | Effort / reuse | Underlying mathematics | Precision | Why it is useful to current rules |
|---|---|---|---|---|---|
| `numpy.concatenate`, `numpy.vstack` | Concatenating along rows preserves feature columns and adds row counts; concatenating compatible arrays along columns adds column count and shape. | **Medium**: reuse `train_test_split`/structural inheritance patterns for `shape`, `row_count`, `column_count`, and `columns`; add an axis-aware calculator. | For row concatenation, `n_out = Σ n_i`, `p_out = p_i`, and `shape_out=(Σn_i,p)`. For column concatenation, `n_out=n_i`, `p_out=Σp_i`, and `shape_out=(n,Σp_i)`. Columns are concatenated only when names are statically available and unique. | Exact under compatible-shape and constant-axis preconditions; otherwise fail closed. | Prevents downstream matrix/feature-count checks from seeing the pre-concatenation shape. It also makes existing feature-order and high-dimensionality checks meaningful after common NumPy assembly. |
| `numpy.hstack` | Preserve row count and compute output feature count/shape for 2-D inputs. | **Low–medium**: same axis-aware shape calculator as above. | `hstack` is column concatenation for 2-D inputs: `n_out=n`, `p_out=Σp_i`. | Exact for 2-D inputs; no claim about value statistics. | Supports current matrix-shape and feature-count checks used by estimator fit rules. |
| `numpy.reshape`, `numpy.ravel`, `ndarray.flatten` | Transfer shape and, where a two-dimensional result is statically known, row/column counts. | **Medium**: new shape calculator; reuse structural inheritance for all value-independent properties only when the target column remains meaningful. | Reshape preserves element count: `∏ shape_out = ∏ shape_in`; `ravel`/`flatten` produce `(N,)`. A 1-D result must not inherit a 2-D feature schema. | Shape is exact; column semantics are exact only for an explicitly tracked compatible reshape. | Directly supports existing “input is a matrix/two-dimensional” rules and avoids false use of stale `column_count` after flattening. |
| `numpy.nan_to_num` | Guarantee `hasna=False`; optionally transfer `min`/`max` only when replacement constants are statically known and no infinities are present in the input. | **Low**: reuse missingness guarantees from `fillna`/`dropna`; add explicit handling for `nan`, `posinf`, and `neginf` defaults. | Each NaN is replaced by a finite value; therefore no NaN remains. Exact extrema require knowing the input extrema and the replacement values: `min_out=min(min_in, replacements)`, `max_out=max(max_in,replacements)`. | Missingness is exact; extrema are conditional and otherwise should remain unknown. | Makes existing no-missing-data checks understand a common NumPy cleanup step before `StandardScaler`, `MinMaxScaler`, Logistic Regression, and similar estimators. |
| `numpy.repeat`, `numpy.tile` | Transfer row count and shape for constant repeats/tiling along a known sample axis. | **Medium**: new axis/repetition calculator; reuse structural guarantees. | Along the sample axis, `n_out = r*n_in` for repeat factor `r`; along the feature axis, `p_out = r*p_in`. Other axes follow NumPy’s documented broadcasting rules and should be rejected unless statically resolved. | Exact for constant integer factors and known axis. | Preserves the inputs to current uniqueness/class-balance and matrix-dimension checks after deliberate replication. Value-level cardinality is not claimed. |

### 2.2 pandas

The pandas proposals focus on DataFrame/Series calls already compatible with
the existing method-endpoint and argument-resolution model. GroupBy, merge,
join, and arbitrary `apply` are intentionally deferred because their lineage
and row multiplicity are not represented precisely enough.

| API endpoint(s) | Guarantee and affected properties | Effort / reuse | Underlying mathematics | Precision | Why it is useful to current rules |
|---|---|---|---|---|---|
| `pandas.concat` (`DataFrame.append` was removed in pandas 2.0) | Transfer columns, row count, column count, and shape for row/column concatenation. | **Medium–high**: reuse NumPy concatenation logic and DataFrame structural helpers; add multi-input argument and axis handling. | For row-wise concat with aligned columns, `n_out=Σn_i`, `columns_out=union/aligned columns`, `p_out=|columns_out|`. For column-wise concat, `n_out=n_i` and `p_out=Σp_i` when indexes align. | Exact for constant axis and statically resolved operands; index-alignment and duplicate-column cases should be conservative. | Enables existing matrix, feature-order, high-dimensionality, and downstream input-shape rules after a very common data assembly step. |
| `DataFrame.astype`, `Series.astype` | Transfer exact `dtype`; preserve structure and value-derived properties when conversion is lossless or explicitly known. | **Low–medium**: reuse inheritance and the existing dtype guarantee pattern; add a constant-dtype resolver and a conservative losslessness precondition. | `dtype_out` is the requested dtype. For lossless casts, values and therefore `nunique`, correlations, and extrema are unchanged. For lossy casts, only dtype/structure should be guaranteed. | Dtype and structure exact; value-statistic inheritance conditional on losslessness. | Current numeric/categorical input rules depend on dtype, and correlation/distribution checks should not be run against stale values after a potentially lossy cast. |
| `DataFrame.replace`, `Series.replace` with scalar-to-scalar mappings | Transfer `hasna`, `nunique`, `value_counts`, `min`, `max`, and `dtype` for statically resolved mappings. | **Medium–high**: new value-count remapping calculator; reuse `fillna`’s frequency/extrema helpers. | For mapping `f`, `count_out(y)=Σ_{x:f(x)=y} count_in(x)`; `nunique_out=|{f(x):x in support}|`; extrema are extrema over mapped support when ordering is known. Missing values require explicit mapping semantics. | Exact for finite, statically known value-count maps; no correlation claim because cross-column pairing can change. | Supports class-balance, cardinality, missingness, and categorical-input checks after label cleanup or category consolidation. |
| `DataFrame.fillna`, `Series.fillna` with scalar constant | Complete the existing `DF-0004`/`DF-0005` gaps and extend exact aggregate transfer. | **Low–medium**: reuse existing `calculate_hasna_property`, `value_counts`, `shape`, `sum`, and `l2_norm` machinery; implement the current stubs rather than a new framework. | If `m` missing entries are filled with `c`, `sum' = sum + m*c`, `sumsq' = sumsq + m*c²`; derive `mean'`, variance, and `l2_norm'` from counts and sums. Correlation requires paired missingness information and is not generally exact; return a conservative invariant only when no missing values existed in either compared column. | `hasna`, frequencies, extrema, sum, and norm can be exact under scalar preconditions; variance is exact if the missing count and second-moment ingredients are available; correlation is conditional, not generally exact. | Directly improves current missing-data, class-balance, variance/distribution, outlier, and correlation rules. It also removes known `NotImplementedError` paths. |
| `DataFrame.drop_duplicates`, `Series.drop_duplicates` | Transfer structure and row count when the duplicate set can be evaluated from the loaded shadow data; otherwise do not inherit row-count-sensitive properties. | **Medium**: reuse `dropna` row handling, but requires either shadow execution or a new duplicate-count property. | `row_count_out = row_count_in - duplicate_rows_removed`; value counts and class balance are recomputed after retaining the configured representative rows. Aggregate properties cannot be derived from `nunique` alone. | Exact only when the shadow dataset can execute the operation; no safe symbolic formula from the current aggregates. | Affects current class-balance, target uniqueness, and row/shape checks. The implementation should be dataset-backed rather than inventing estimates. |
| `DataFrame.sample`, `Series.sample` with constant `n`/`frac` | Transfer columns and sampled row count; preserve no exact distribution statistics. | **Low–medium**: reuse `train_test_split` output-index and row-count logic; add `n`, `frac`, `replace`, and `random_state` handling. | Without replacement, `n_out=n` or `round(frac*n_in)` according to pandas semantics; with replacement, repeated rows mean value counts and distribution change unpredictably from aggregate inputs. | Structure/row count exact for statically known parameters; distribution properties unknown unless shadow execution is used. | Keeps current matrix, feature-order, and row-count checks sound after sampling without falsely inheriting mean, variance, or correlation. |
| `DataFrame.drop(columns=...)` and `DataFrame.drop(index=...)` | Extend existing `DF-0006` from columns to index/row drops and transfer shape/row count for constant labels. | **Low**: reuse the existing column-drop calculator and `dropna` row calculator. | Column drop removes named features; row drop subtracts the number of selected existing index entries. Value statistics are not inherited after row removal. | Exact for literal labels against a shadow-resolved index; otherwise only column structure is safe. | Improves feature-order, matrix-shape, and missing-data checks for common selection code. |
| `DataFrame.sort_values`, `Series.sort_values` | Preserve all value properties and row/column structure; explicitly treat row order as unchanged for set-based properties but not as a new property. | **Low**: reuse copy/inheritance guarantee. | Sorting is a permutation of rows: multiset-based statistics (`value_counts`, extrema, mean, variance, correlations) are unchanged; index/order-sensitive semantics are outside the current property suite. | Exact for current properties. | Prevents unnecessary loss of guarantees in pipelines that sort before fitting, while avoiding a new order property. |

### 2.3 scikit-learn

These are estimator transformations whose constructor, `fit`, `transform`, and
`fit_transform` call histories match the current state model. Each guarantee
must distinguish fit-time statistics from transform-time input statistics, as
the existing scaler guarantees do.

| API endpoint(s) | Guarantee and affected properties | Effort / reuse | Underlying mathematics | Precision | Why it is useful to current rules |
|---|---|---|---|---|---|
| `sklearn.impute.SimpleImputer.fit_transform`, `.transform` | Guarantee `hasna=False` when the configured strategy replaces missing values and `keep_empty_features`/indicator behavior is resolved; transfer structure. | **Medium**: reuse `StandardScaler`/`LabelEncoder` missingness and structural guarantees; add fit-state/statistic lookup for learned fill values. | Every missing entry in an imputable feature is replaced by a learned constant (mean, median, most-frequent, or fixed value), so `hasna_out=False` for retained features. Column count can change when empty features are dropped. | Missingness exact under documented parameter preconditions; shape exact only after handling empty-feature policy. | Directly strengthens existing no-missing-data checks before estimators that reject NaNs. |
| `sklearn.preprocessing.RobustScaler.fit_transform`, `.transform` | Transfer dtype/structure and exact monotonic correlation invariance; calculate mean/min/max only for known affine configuration where the fit center and scale are available. | **Medium**: reuse StandardScaler affine-transfer helpers; use existing `median`, `q25`, `q75`, `min`, and `max`. | Per feature, `z=(x-center)/scale`, where `center` is the median and `scale=Q_{q_high}-Q_{q_low}`. With positive scale, Pearson/Spearman/Kendall rank relationships are preserved (sign changes only if a negative scale were allowed, which sklearn does not use). | Correlation, skew, kurtosis, and z/MAD-score invariance are exact. With the default `quantile_range` and `unit_variance=False`, the fitted center and scale are exactly the existing `median`, `q25`, and `q75` properties (both use linearly interpolated percentiles), so location statistics, `std`, and `variance` are exact. | Current correlation and fitted/transform distribution rules can reason through a robust scaler instead of treating it as an opaque operation. |
| `sklearn.preprocessing.MaxAbsScaler.fit_transform`, `.transform` | Transfer structure, dtype, and correlation invariance; calculate min/max from the input extrema and learned positive max-absolute scale. | **Medium**: reuse affine scaler calculators and existing `min`/`max`; compute `max(abs(min),abs(max))`. | `z=x/M`, where `M=max_i |x_i|`; positive scaling preserves all three correlations and maps extrema to `min/M`, `max/M`. | Exact: location statistics, `std`, `sum`, and `l2_norm` are divided by `M`, `variance` by `M²`; correlation and shape-statistic invariance exact. | Helps current correlation and outlier/range reasoning for a common scaler while preserving conservative treatment of distribution statistics. |
| `sklearn.preprocessing.OneHotEncoder.fit_transform`, `.transform` | Transfer numeric dtype, no missingness in emitted one-hot columns, output column count/shape, and output column names when categories are statically resolved. | **Medium–high**: reuse `get_dummies` column/shape/dtype calculators; add estimator learned-category state and unknown-category policy. | For feature `j` with `k_j` learned categories, output width is `Σ_j k_j` (minus dropped categories); each emitted indicator is in `{0,1}`, and unknown handling determines whether rows remain valid. | Width and dtype exact with learned categories; output missingness exact for supported unknown policies; frequencies and correlations not generally exact. | Feeds current numeric-input, matrix-shape, and feature-order checks after categorical encoding, a major missing preprocessing path. |
| `sklearn.preprocessing.OrdinalEncoder.fit_transform`, `.transform` | Transfer numeric dtype, structure, and a cardinality upper bound; guarantee no missingness only when unknown/missing handling is configured to a numeric code. | **Medium–high**: reuse LabelEncoder dtype/missingness and categorical encoding preconditions; output cardinality needs a bounded-property representation. | Each category maps to an integer code. For feature `j`, `nunique_out ≤ n_categories_j` plus any configured unknown/missing code; ordering is nominal, not ordinal in the statistical sense. | Dtype/structure exact; cardinality is a bound rather than an exact value unless categories are fully known. | Current numeric-input and feature-cardinality rules can distinguish safe encoded inputs from categorical object inputs. |
| `sklearn.preprocessing.PolynomialFeatures.fit_transform`, `.transform` | Transfer exact output feature count and shape; preserve numeric dtype; do not inherit correlations or variance. | **Medium**: new combinatorial feature-count calculator; reuse structural guarantees and constructor argument resolution. | For `p` input features, degree `d`, and `include_bias`, the number of monomials is `C(p+d,d)` (or the documented min/max-degree difference), minus one when bias is excluded; `n_out=n_in`. | Shape/column count exact for constant degree and interaction settings; value statistics unknown. | Directly affects current high-dimensionality, matrix-shape, and feature-order checks, especially the KNN/SVC/tree family. |
| `sklearn.decomposition.PCA.fit_transform`, `.transform` | Transfer exact output shape/column count for `n_components`; transfer dtype; no broad inheritance of per-feature statistics. | **Medium**: reuse structural transformation patterns; resolve learned component count and output index. | `X' = (X-μ)V`; output width is `n_components` (or the resolved solver-dependent count). Centering changes means, and rotation changes marginal statistics. | Shape exact; means/correlations are not generally exact from current properties. | Prevents stale feature counts from reaching current dimensionality and matrix-shape rules after a standard dimensionality-reduction step. |
| `sklearn.feature_selection.SelectKBest`, `VarianceThreshold` with constant threshold and statically known selected features | Transfer shape/columns only when selected indices can be resolved from fitted state; otherwise preserve a conservative upper bound, not an inherited count. | **High within current model**: requires fit-state output metadata and selection lineage; reuse subscript/column-selection calculators once metadata is available. | Selection is a projection onto a learned subset. `p_out=k` for `SelectKBest(k)` when enough features exist; for variance threshold, `p_out` equals the count of features with variance above threshold. | Exact only with learned selection metadata; parameter-only shape is insufficient for data-dependent selectors. | Affects current feature-order, shape, and high-dimensionality checks, but should follow the fit-state work rather than guess from the threshold. |

### 2.4 imbalanced-learn

imbalanced-learn is a natural extension because its samplers commonly sit
between pandas/scikit-learn preprocessing and estimator fitting. The project
already has the relevant target properties (`row_count`, `value_counts`,
`nunique`, `unique`, `hasna`, `columns`, `shape`, `dtype`, correlations,
moments, extrema, and norms), but it does not model sample-selection or
synthetic-sample lineage. These guarantees should be attached to
`fit_resample`, with `output_idx` distinguishing the returned `X` and `y`.

| API endpoint(s) | Guarantee and complete property effect | Effort / reuse | Underlying mathematics | Precision | Why it is useful to current rules |
|---|---|---|---|---|---|
| `imblearn.over_sampling.RandomOverSampler.fit_resample` | `columns`, `column_count`, `dtype`, and feature width are invariant; `row_count`, target `nunique`, and target `value_counts` are calculated from `sampling_strategy`; `hasna` is invariant for copied rows; feature frequencies and all moments, extrema, correlations, VIF, norms, and distribution tests change and must not be inherited without class-conditional data. | **Medium**: reuse `train_test_split` output mapping and existing frequency/row-count properties; add strategy resolution. | Samples are copied. For each class `c`, `count'_c` is the requested target count and `n' = sum(count'_c)`; feature statistics become class-weighted aggregates. | Structure and target counts exact with a static strategy; other value properties require new class-conditional properties or shadow execution. | Supports class-imbalance, cardinality, target-uniqueness, matrix-shape, and missing-data checks. |
| `SMOTE.fit_resample`, `BorderlineSMOTE.fit_resample`, `SVMSMOTE.fit_resample`, `KMeansSMOTE.fit_resample`, `ADASYN.fit_resample` | Structure, width, and dtype are invariant; target counts are strategy-derived; `hasna=False` is conditional on complete valid input; `nunique`, `unique`, feature `value_counts`, moments, extrema, correlations, VIF, norms, and distribution tests are changed/unknown. | **Medium–high**: reuse strategy/output handling; add a conservative synthetic-row contract. | Synthetic rows are interpolations or adaptive interpolations of minority neighbors. Target counts are prescribed, but joint and marginal distributions are not determined by current properties. | Target counts/structure exact; missingness conditional; other properties unknown or bounded. | Improves class-balance and shape reasoning while preventing false distribution/correlation inheritance. |
| `SMOTENC.fit_resample`, `SMOTEN.fit_resample` | Same structural and target-count effects as SMOTE; categorical feature `nunique`, `unique`, and `value_counts` can change within learned support; numeric/categorical status and missingness are conditional on encoder/feature metadata; all joint statistics are unknown. | **High**: additionally resolve categorical feature indices and encoding semantics. | Continuous features are interpolated while categorical features are sampled from neighbors (`SMOTENC`); `SMOTEN` operates on categorical data. | Target counts exact; feature-level cardinality and statistics conservative. | Supports class-balance and numeric/categorical checks without stale cardinality/correlation facts. |
| `RandomUnderSampler.fit_resample` | Structure, width, and dtype are invariant; `row_count`, target `nunique`, and target `value_counts` are strategy-derived; `hasna` can only lose rows and is exact only with selected indices; every row-dependent statistic (frequencies, moments, extrema, correlations, VIF, norms, tests) is changed/unknown. | **Medium**: reuse RandomOverSampler strategy logic; add selected-subset handling. | Retain `count'_c` rows per class and `n' = sum(count'_c)`; the retained subset changes class-conditional statistics. | Structure/counts exact with static strategy; feature statistics require shadow-selected indices. | Directly affects class-balance, cardinality, target-uniqueness, row-count, and shape rules. |
| `TomekLinks.fit_resample`, `EditedNearestNeighbours.fit_resample`, `RepeatedEditedNearestNeighbours.fit_resample`, `AllKNN.fit_resample`, `NeighbourhoodCleaningRule.fit_resample`, `OneSidedSelection.fit_resample`, `CondensedNearestNeighbour.fit_resample`, `NearMiss.fit_resample`, `InstanceHardnessThreshold.fit_resample` | `columns`, `column_count`, and dtype are invariant; `0 <= row_count_out <= row_count_in`; exact row count, target frequencies, `hasna`, and all value properties are unknown unless selected indices are shadow-executed. | **High**: requires selected-index metadata or shadow execution; reuse structural inheritance only for unaffected metadata. | These are data-dependent subset selectors. The retained set depends on neighbors, labels, hardness, or an estimator, so no current aggregate property determines its size or statistics. | Columns/dtype exact; all row/value properties bounded or unknown. | Prevents false claims about class balance, missingness, correlation, outliers, and distribution similarity after cleaning. |
| `SMOTEENN.fit_resample`, `SMOTETomek.fit_resample` | Compose SMOTE plus cleaning: structure/dtype invariant; final row count, target frequencies, missingness, and every value property are unknown unless both stages are resolved. | **High**: compose sampler transfer contracts and stop at the first unknown stage. | Output is a synthetic oversampling stage followed by a data-dependent selector; final counts depend on both generated and removed rows. | Structure exact; all other effects conservative. | Relevant to class-balance and estimator-input rules without unsound two-stage inheritance. |
| `imblearn.pipeline.Pipeline.fit_resample` | Compose each supported sampler guarantee; preserve an exact fact only when every prior stage preserves it, otherwise propagate unknown. | **High / infrastructure**: requires chain composition in call tracing; reuse scaler fit-history patterns. | `G_total = G_k composed with ... composed with G_1`; unknown is absorbing for unsupported properties. | Exact only for fully supported exact stages. | Enables reliable rule evaluation for common sampler pipelines. |

### 2.5 Complete property-impact ledger

This ledger is the authoritative checklist for every proposed guarantee group.
“Unknown” means the implementation must not inherit the input property.

| Guarantee group | Structure (`columns`, `column_count`, `shape`, `row_count`) | Type/missingness (`dtype`, numeric/categorical, `hasna`) | Cardinality/frequencies (`nunique`, `unique`, `value_counts`) | Moments/extrema (`mean`, `median`, `q25`, `q75`, `std`, `variance`, `sum`, `min`, `max`) | Dependence/outliers (`pearson`, `spearman`, `kendall`, `vif`, `max_z_score`, `max_mad_score`) | Norms/distribution (`l2_norm`, `skew`, `kurtosis`, normality tests) |
|---|---|---|---|---|---|---|
| NumPy concatenate/stack | Row/column formulas exact when shapes and axis are static | Dtype generally preserved; numeric status preserved | Unknown after multi-input combination | Unknown unless same-column row concatenation is explicitly aggregated | Unknown | Unknown |
| NumPy reshape/ravel/flatten | Shape exact; semantic columns invalidated by 1-D output | Dtype preserved | Multiset-invariant for reshape/flatten | Invariant for value-preserving reshape | Invariant only while paired feature semantics remain valid | Invariant for value-preserving reshape |
| NumPy `nan_to_num` | Invariant | Numeric output; `hasna=False` exact | Invariant except replaced NaNs enter support | Changed; exact only with replacement counts | Changed if NaNs were paired; otherwise invariant | Norm/tests changed |
| pandas concat | Columns/shape exact only for aligned static inputs | Recompute per output column | Recompute/aggregate | Recompute or unknown | Unknown except proven unchanged pairing | Recompute/unknown |
| pandas `astype` | Invariant | Requested dtype exact | Invariant only for lossless casts | Invariant only for lossless casts | Invariant only for lossless casts | Invariant only for lossless casts |
| pandas `replace` | Invariant | May change; recompute missingness | Remap counts exactly for finite literal maps | Recompute from mapped counts | Unknown unless proven affine | Recompute/unknown |
| pandas `fillna` | Invariant | `hasna=False` for filled target; dtype may coerce | Add/merge replacement counts | Recompute from missing count/value | Invariant only with no paired missingness | Norm/tests changed |
| pandas drop/sample/sort | Columns invariant; row count exact only for resolved drops/sample parameters; sort preserves shape | Sort invariant; row operations require evaluation | Drop/sample unknown; sort invariant | Drop/sample unknown; sort invariant | Drop/sample unknown; sort invariant | Drop/sample unknown; sort invariant |
| StandardScaler/MinMaxScaler, RobustScaler/MaxAbsScaler | Invariant | Output dtype known; missingness follows estimator semantics | One-to-one feature cardinality invariant | Affine formulas where learned parameters exist | Positive affine correlation invariant; outlier scores generally change | Norm/tests changed or formula-derived |
| SimpleImputer | Columns may drop empty features; row count invariant | Output dtype strategy-dependent; retained output has no missing values | Recompute | Recompute using learned fill values | Changed when imputation occurs | Recompute |
| OneHotEncoder/OrdinalEncoder | Output width exact only with learned categories | Numeric output; missingness conditional on policy | One-hot frequencies require category counts; ordinal cardinality is bounded | Recompute | Unknown except with joint category counts | Recompute |
| PolynomialFeatures/PCA/selectors | Width/columns exact only from static or learned metadata; row count invariant | Numeric/selected dtype preserved | Unknown/recompute | Unknown except selected original columns | PCA/polynomial dependence unknown; selected-column dependence inherited per retained column | Unknown/recompute |
| imbalanced-learn over-samplers | Columns/width invariant; row count and target counts strategy-derived | Dtype invariant; `hasna` conditional for synthetic methods | Target counts exact; feature frequencies changed/unknown | Changed/unknown | Changed/unknown | Changed/unknown |
| imbalanced-learn under-samplers | Columns/width invariant; row count only exact for resolved strategy, otherwise bounded | Dtype invariant; missingness depends on selected rows | Target frequencies unknown for data-dependent selectors | Changed/unknown | Changed/unknown | Changed/unknown |
| imbalanced-learn combined samplers/pipelines | Structure composes stage-by-stage | Type/missingness composes conservatively | Unknown after first unresolved stage | Unknown after first unresolved stage | Unknown after first unresolved stage | Unknown after first unresolved stage |

### 2.6 Deliberate exclusions from the first iteration

The following are relevant transformations but should not be implemented as
first-iteration guarantees under the current trace model:

- `DataFrame.groupby(...).transform/agg`, `merge`, and `join`: output row
  multiplicity, alignment, and cross-column lineage are data-dependent.
- `DataFrame.apply` and `sklearn.preprocessing.FunctionTransformer` with an
  arbitrary callable: the callable is not a statically known transfer
  function.
- `sklearn.compose.ColumnTransformer` and `Pipeline` composition: useful, but
  they require explicit branch-wise lineage and feature-name composition.
- `QuantileTransformer`, `PowerTransformer`, and `KBinsDiscretizer`: they
  could support structure and monotonicity facts, but exact values and
  cardinalities require learned-state representations not currently exposed.

These should be revisited after the property/lineage representation can carry
bounds, learned metadata, and branch composition.

## 3. Proposed property-suite extensions

### 3.1 Required properties for the first iteration

**No new shadow property is strictly required for the first-iteration
guarantees above.** They can use the existing structure, missingness,
frequency, dtype, extrema, quantile, moment, correlation, and norm properties.
This is intentional: adding transfer functions before adding a property
representation for bounds and learned state is lower risk and immediately
benefits current rules.

The traceability is therefore:

| Existing property used by proposed guarantees | Proposed guarantees | Existing rule consumers |
|---|---|---|
| `shape`, `row_count`, `column_count`, `columns` | NumPy concat/stack/reshape/repeat/tile; pandas concat/sample/drop; OneHotEncoder, PolynomialFeatures, PCA, selectors | Matrix dimensionality, feature-order, high-dimensionality, train/evaluation compatibility |
| `hasna` | NumPy `nan_to_num`; pandas `fillna`, replacement, sample/drop; `SimpleImputer`, encoders | No-missing-data checks |
| `dtype` and derived numeric/categorical checks | pandas `astype`; OneHotEncoder, OrdinalEncoder, scalers, PCA, PolynomialFeatures | Numeric/categorical estimator-input checks |
| `nunique`, `unique`, `value_counts` | pandas replacement/fillna/drop-duplicates; OrdinalEncoder | Cardinality, class balance, target uniqueness, categorical-input checks |
| `mean`, `median`, `q25`, `q75`, `std`, `variance`, `sum`, `min`, `max`, `l2_norm` | pandas scalar `fillna`; RobustScaler and MaxAbsScaler; existing affine transfer completion | Distribution similarity, normality, outlier/range, and scaler-sensitivity checks |
| `pearson`, `spearman`, `kendall` | pandas lossless casts/sorts; RobustScaler and MaxAbsScaler invariants; conservative fillna cases | High pairwise-correlation checks |
| `columns`, `column_count`, `shape`, `row_count`, `dtype`, `hasna` | All imbalanced-learn sampler groups | Matrix shape, numeric/categorical input, and missing-data checks |
| `nunique`, `unique`, `value_counts` | imbalanced-learn over-samplers, under-samplers, and combined samplers | Class balance, cardinality, and target uniqueness checks |
| All value-derived properties | imbalanced-learn samplers as changed/unknown unless shadow-executed or supported by new conditional properties | Prevents unsound inheritance in distribution, correlation, and outlier rules |

### 3.2 Recommended second-wave property additions

These are not prerequisites for the first iteration and are listed to make
the next expansion explicit and traceable. They should be added only together
with a consumer that benefits from the fact; no new rule is proposed here.

| New property | How it can be calculated | Future guarantees enabled | Why it is not required now |
|---|---|---|---|
| `is_finite` (or a precisely defined extension of `hasna`) | For numeric Series, evaluate `isfinite`; for DataFrame input, aggregate per target column. | Exact guarantees for `numpy.nan_to_num`, pandas replacement, and imputation when infinities are handled separately. | Current rules request `hasna`, not a separate finite-value property; first iteration can guarantee NaN removal without claiming infinity removal. |
| `second_moment` / `sum_of_squares` | Calculate `Σx²` on the shadow Series, with the same missing-value convention as `sum` and `variance`. | Exact variance, norm, and affine transfers for more pandas replacements and scalers. | Existing `l2_norm`, `sum`, and shape are enough for the highest-value affine cases; adding this would reduce calculator algebra and clarify numerical conventions. |
| `duplicate_count` | Count duplicate rows or duplicate values with the same subset/NA semantics as the target pandas operation. | Exact `drop_duplicates` row counts and class-frequency transfer. | No current aggregate property can derive it; the first iteration should use shadow execution or defer the guarantee. |
| `property_bound` (interval/upper-bound result rather than a scalar) | Represent facts such as `nunique ≤ k`, `column_count = p`, or `correlation is unchanged` with explicit bound/invariant semantics. | OrdinalEncoder, selectors, KBinsDiscretizer, and conservative correlation guarantees. | This is a guarantee-calculator protocol change, not merely a new shadow calculator; it should be designed separately. |
| `learned_metadata` for fitted transformers | Record categories, selected indices, learned centers/scales, and component counts from supported fit calls. | OneHotEncoder unknown-category handling, selectors, PCA, and learned quantile/bin transforms. | Current guarantee context can follow calls but does not expose a uniform learned-state object. |

The bidirectional mapping is explicit: every first-wave guarantee row names
only properties in the first table, and every proposed second-wave property
row names the deferred guarantees that would consume it. No second-wave
property is being smuggled into a first-wave precision claim.

## 4. Recommended delivery order and validation criteria

1. **Close existing correctness holes first.** Implement the scalar
   `fillna` variance/correlation cases that are mathematically justified,
   replace the `get_dummies` stubs with either exact preconditioned results or
   explicit unsupported cases, and add tests for each currently supported
   endpoint/property pair.
2. **Add structural transfer functions.** Implement NumPy shape operations,
   pandas concat/sample/drop extensions, and scikit-learn
   PolynomialFeatures/PCA structure. Validate exact shape, columns, row count,
   and output-index behavior.
3. **Add missingness and type transformations.** Implement `nan_to_num`,
   `SimpleImputer`, `astype`, and encoder dtype/shape guarantees. Test both
   constant-parameter and unresolved-parameter paths; unresolved paths must
   raise rather than return a success-shaped fallback: a `NotImplementedError`
   for statically unresolvable or unsupported configurations, a `ValueError` for
   configurations the library itself would reject, and no applicable guarantee
   (a `GuaranteeSelectionError`) for properties that are unknown after the
   operation.
4. **Add affine and frequency transformations.** Implement RobustScaler,
   MaxAbsScaler, scalar replacement, and the remaining frequency-preserving
   cases. Test invariants against direct pandas/scikit-learn calculations.
5. **Add learned-state-dependent guarantees.** Only after fit metadata is
   represented should OneHotEncoder learned categories and data-dependent
   selectors be enabled.
6. **Add resampling guarantees.** Start with `RandomOverSampler`,
   `RandomUnderSampler`, and static-strategy contracts; then add synthetic
   over-samplers with conservative value-property handling; finally add
   data-dependent cleaners, combined samplers, and sampler pipelines.

For each guarantee, validation should include:

- a positive case for every supported endpoint alias;
- a violating-rule case and a non-violating-rule case where the guarantee
  changes the requested property;
- unsupported dynamic arguments and incompatible shapes;
- fit versus transform data, including distinct distributions;
- missing and constant columns;
- sampled versus full shadow data; and
- numerical conventions (`ddof`, quantile interpolation, NaN handling, and
  integer rounding) matching the pinned library versions.

## 5. Other relevant libraries for a later expansion

These are outside the first iteration except for imbalanced-learn, which is
covered in section 2.4. The remaining libraries are relevant because they
frequently appear around NumPy, pandas, and scikit-learn pipelines.

| Library | Why relevant | Brief example future guarantees |
|---|---|---|
| SciPy (`scipy.stats`, `scipy.special`) | Already a project dependency and commonly used for imputation, winsorization, transforms, and statistical preprocessing. | `scipy.stats.zscore` could transfer mean/std; `scipy.stats.mstats.winsorize` could provide bounded extrema; rank transforms could provide monotonic-correlation invariants. |
| statsmodels | Already a dependency and used by the current `vif` property; often supplies preprocessing-adjacent transformations and statistical diagnostics. | `add_constant` could transfer column count and exact constant-column metadata; design-matrix builders could preserve numeric/dimension facts. |
| Polars | A popular pandas alternative in modern ML data preparation. | `DataFrame.with_columns` with known casts could transfer dtype; `drop_nulls` could transfer `hasna` and row count when shadow-executable; `concat` could transfer shape. |
| category-encoders | Widely used for target, ordinal, and one-hot encodings not covered by core scikit-learn. | `OneHotEncoder`-like width/dtype guarantees; target encoding could transfer numeric dtype but should not inherit target-independent statistics. |
| Feature-engine | Popular preprocessing package with explicit transformers for winsorization, imputation, and selection. | Winsorizer could guarantee bounded min/max; `DropMissingData` could guarantee `hasna=False` and a shadow-computed row count. |

The order for these libraries should follow the same rule relevance criterion:
support a transformation only when its effect can be represented with an
existing property or an explicitly designed bound/invariant, and do not infer
exact statistics from insufficient aggregates.

## 6. Implementation decisions for the first increment

The first implementation increment follows the current guarantee protocol and
does not add shadow properties. Every property that is not listed below is
unknown after the operation: no guarantee applies to it, so requesting it
raises a `GuaranteeSelectionError` instead of inheriting a stale value.

| Endpoint(s) | Implemented guarantees | Deliberately unsupported |
|---|---|---|
| `DataFrame.fillna` | `mean`, `variance`, and `std` are pooled exactly from the non-missing count, mean, sample variance, missing count, and scalar fill value. Correlations are inherited only when no column of the frame contains missing values. | Non-numeric or non-constant fill values, `limit`, and correlations once any column is filled. |
| `numpy.concatenate`, `numpy.vstack`, `numpy.hstack` | `shape`, `row_count`, and `column_count` (2-D results only), following NumPy's dimension rules, including `axis=None` flattening and the 1-D promotion of `vstack`/`hstack`. | Non-literal input sequences; all value properties. |
| `pandas.concat` | Row-wise: `row_count`, `shape`, and joined `columns` (`join`, `sort`). Column-wise: appended `columns` and `column_count`. | Column-wise row counts (rows are aligned on the untracked index), Series inputs, duplicate labels, and `keys` on the column axis. |
| `SimpleImputer` | `hasna=False` unless a constant `NaN` fill value is configured; `row_count`; `columns`/`column_count`/`shape` when `add_indicator=False` and no feature is dropped for being empty during fitting; `float` dtype for the mean and median strategies. | Indicator columns and value statistics. |
| `RobustScaler`, `MaxAbsScaler` | Structure, `hasna`, and `nunique` are inherited; `pearson`, `spearman`, `kendall`, `skew`, `kurtosis`, `max_z_score`, and `max_mad_score` are invariant under positive affine maps; dtype follows sklearn's float promotion; the affine statistics of section 2.3 are calculated from the fitted data. | `l2_norm` and `sum` for `RobustScaler` (they require the centered second moment and row count), non-default quantile ranges, and `unit_variance`. |
| `RandomOverSampler.fit_resample` | Per-class target counts follow imblearn's `check_sampling_strategy` for string, float, and dict strategies, giving `row_count`, `shape`, and the label `value_counts`. Schema, `hasna`, and (without `shrinkage`) `nunique`, `unique`, `min`, and `max` are inherited. | Feature frequencies, moments, correlations, and tests; callable strategies; ambiguous minority classes. |

The same audit corrected `StandardScaler`, whose `hasna` guarantee claimed that
missing values were removed; StandardScaler keeps them, so `hasna` is now
inherited.

For `fillna`, correlation is different from the moments: replacing missing
values changes pairwise alignment, and the current properties do not retain the
missingness pattern of both columns. Because correlation properties are
calculated against every column, the guarantee requires all columns of the
frame to be complete. A tempting alternative would be to approximate
correlation by filling each column independently and reusing the old
correlation, but that can create a materially false rule result, so it is
intentionally not used.

The `get_dummies` stubs (step 1 of section 4) are not part of this increment
and remain open, as do synthetic and data-dependent imbalanced-learn samplers.
