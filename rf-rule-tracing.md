# Deep dive into RandomForest documentation (v1.8.0)

References:
- [Random Forest Docs](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [Ensembles Docs](https://scikit-learn.org/stable/modules/ensemble.html#random-forests-and-other-randomized-tree-ensembles)
- [Decision Trees Docs](https://scikit-learn.org/stable/modules/tree.html#tree-mathematical-formulation)
- [Post DT Pruning](https://scikit-learn.org/stable/auto_examples/tree/plot_cost_complexity_pruning.html#sphx-glr-auto-examples-tree-plot-cost-complexity-pruning-py)
- [Monotonicity](https://scikit-learn.org/stable/auto_examples/ensemble/plot_monotonic_constraints.html#sphx-glr-auto-examples-ensemble-plot-monotonic-constraints-py)
    - [Monotonicity with ensembles](https://scikit-learn.org/stable/modules/ensemble.html#monotonic-cst-gbdt)

## Implementation decisions

- Trees in the forest use the best split strategy (similar to [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html#sklearn.tree.DecisionTreeClassifier)).
    - "best": The feature with most importance when constructing a new decision node is always picked. It performs a greedy exhaustive search (see [docs](https://scikit-learn.org/stable/modules/tree.html#tree-mathematical-formulation)).
    - "random": A random threshold is picked for each feature, and the best one of those is picked (see [docs](https://scikit-learn.org/stable/modules/tree.html#tree-mathematical-formulation)).
        - [taken from a blog; the following is not true] Features are picked proportionally to their importance when constructinga new decision node.

- Only if `bootstrap` is true (this is the default), will the underlying decision trees use bootstrapped data.
    - `max_samples` is not used when bootstrap is false.


- `max_samples` should be None, integer (less than the dataset row count), or a float (0.0, 1.0]
    - default = None
    - When it's 1.0 (float), there's no need to use `bootstrap`.
    - When it's None, it uses the number of rows in the dataset? (I think; this would not make sense, though; double-check this).

- Missing data: `DecisionTreeClassifiers` have support for NaN data when splitter='best' (which is used by default in RF), with loss in {'gini', 'entropy', 'log_loss'}
    - All misisng data in a sub-dataset is assigned either to the left or right node, based on which yields most information. This information is stored as part of the model's decision point, and re-used in prediction.
    - If both sides are equally good, NaNs go to the right side.
    - If training data has no missing data, and testing data does, it will be assigned to the child with the largest samples.
        - Weird. We're just assuming the data points are in the majority class then?


- input data to forest classifiers has to be sparse or dense.
- predicted variable can be multi-output.

- In practice the variance reduction is often significant hence yielding an overall better model.


- Stopping conditions:
    - `min_samples_split` when this is too big proportionally to the dataset, the tree becomes very shallow.
    - `max_depth` when this is too small, the tree is very shallow, when it is too big, the tree might be enormous.
    - `min_impurity_decrease` when this is too lare, the tree becomes very shallow
    - [TODO] (Different estimators potentially have additional stopping conditions as well.)

- Tree pruning: whether nodes are removed after training based on a minimum information gain.
    - `ccp_alpha` is the minimum information gain. Default = 0. Too large prunes everything, too little prunes nothing.
        - `DecisionTree` provides an attribute interfacte for this `cost_complexity_pruning_path`. This provides a list of alphas, which you can iterate over to find the best one. This one functions similar to the fit method, but provides a different output (and doesn't actually fit the model).
    - Very similar metric: `min_impurity_decrease`: which defines that the impurity improvement must be at least greater than a threshold before a new decision node is added.


- `min_weight_fraction_leaf` the minimum sum of data point weights in a leaf node. Only relevant when your samples have weights.

- `max_features`: Note: the search for a split does not stop until at least one valid partition of the node samples is found, even if it requires to effectively inspect more than max_features features.
    - What does this mean exactly? 

- `oob_score` only valid when `bootstrap=True`. OOB score is an estimator that tests a tree using data points that were not in its own bootstrapped data subset. If True, it uses accuracy, False, it doesn't do anything, and otherwise it should be a callable. The attribute `oob_score_` can thus only be used after the fact when the `oob_score` is set in the constructor.
    - When `oob_score=True` it suffers from all the issues that `accuracy` suffers from.

- `random_state` should be set for consistency.

- `warm_start=True` (default = False) requires a previous fit call.

- `class_weight`: multi-output weight can have dimensionality of the number of output classes. Single output just expect an array (I guess?), multi-output, expects an array of dicts, where each entry in the array represents an predicted variable, and each key-value element in the dictionary represents the label plus corresponding weight.
    - this can be either a string of pre-specified values (balanced [$n_samples / (n_classes * np.bincount(y))$], or balanced_subsample (same thing but from bootstrap)), a dict (where the keys are the class labels and the values are the weights), or an array with dicts (where each dict is a mapping from class label to weight, and the array represents the multiple output variables; in a multiclass/multilabel setting).
    - The specified weights MUST be positive.

- `monotonic_cst` - set to enforce monotonicity of the predictions. Can be 'increasing', 'decreasing', or None. Needs to have same shape as input data columns, where valid settings are [-1, 0, 1]
    - not supported with multiclass or multioutput classifications, and classifications with missing data.
    - This is wholly dependent on domain knowledge.
        - Does not enforce monotonicity in globally in the model, it only does so locally.
    - requires non-categorical data.

- Large datasets should be somewhat managed to prevent long computation time:
    - Set parameters for controlling the size of trees: max_depth, min_samples_leaf, n_estimators, min_samples_split, min_weight_fraction_leaf, max_leaf_nodes, min_impurity_decrease, bootstrap + max_samples

- `fit(sample_weight)`
    - Sample weights must have same length as input data. Sample weights must be positive.
