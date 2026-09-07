# Methodology audit

This file separates **what the notebooks actually did** from **what would be needed for a defensible final performance claim**. It does not rewrite the notebooks or retroactively present later criticism as if it guided the original implementation.

## 1. The estimator is not C4.5

Both notebooks repeatedly label the model “Decision Tree C4.5” because the estimator is created with:

```python
DecisionTreeClassifier(criterion="entropy", ...)
```

That label is technically wrong.

Scikit-learn states that its decision-tree implementation uses an optimized CART algorithm. Its documentation distinguishes CART from C4.5 and notes that `criterion="entropy"` controls the impurity criterion used to choose splits; it does not switch the estimator to the C4.5 algorithm.

Source: https://scikit-learn.org/stable/modules/tree.html#tree-algorithms-id3-c4-5-c5-0-and-cart

**Documentation decision:** this repository calls the fitted model an **entropy-based scikit-learn decision tree**. The notebook code is not changed.

## 2. The dataset description is incomplete

What the notebook outputs establish:

- 292 rows;
- 18 columns;
- target classes `Tepat Waktu` and `Tidak Tepat Waktu`;
- 178 and 114 records in those classes;
- eight predictors used for modeling;
- target-label consistency with `JUMLAH_SEMESTER <= 8`.

What the notebooks do **not** establish:

- source institution in a documented, citable form;
- collection period for the 292 modeling records;
- sampling frame;
- inclusion/exclusion criteria;
- whether the rows represent all eligible students or a subset;
- missing-value status;
- duplicate-row status;
- legal or ethical basis for public redistribution;
- dataset license.

The output of `dataset.head()` includes `NIM` and `NAMA`. Publishing the notebook with those outputs intact would expose identifiable student information. The dataset itself should not be added to a public repository without explicit authorization and a documented reason.

## 3. The target is internally checked, but its substantive definition is assumed

The code reconstructs the label with:

```text
JUMLAH_SEMESTER <= 8  -> Tepat Waktu
JUMLAH_SEMESTER > 8   -> Tidak Tepat Waktu
```

and reports zero inconsistencies against `LABEL_KELULUSAN`.

That proves internal agreement between the stored label and the rule used in the notebook. It does **not** establish that eight semesters is the correct institutional, regulatory, or research definition for every context. No external policy or academic regulation is cited in the notebook.

The modeling question is therefore best stated as:

> classify the notebook's stored on-time-graduation label from semester 1–4 IP and SKS variables.

That is narrower than claiming a general predictor of university graduation outcomes.

## 4. The class distribution is skewed, but the need for balancing is not established by the counts alone

The target counts are 178 versus 114, approximately 60.96% versus 39.04%, or a majority-to-minority ratio of 1.56:1.

Calling this “imbalanced” is descriptively defensible because the classes are unequal. Calling it **severely** imbalanced would not be supported by the notebook.

The decision to apply random undersampling, SMOTE, or class weights should depend on the actual error costs and validated performance. The notebooks do not state a domain cost for:

- predicting `Tepat Waktu` when a student is actually `Tidak Tepat Waktu`;
- predicting `Tidak Tepat Waktu` when a student is actually `Tepat Waktu`.

Without that cost definition, accuracy is a convenient selection metric, not a justified operational objective.

## 5. The outlier count is easy to misread

The notebooks use the 1.5 × IQR rule independently on each feature and print a total of 126 “outliers.”

That number is a **sum of feature-level flags**, not necessarily 126 distinct students. One row can be counted more than once.

There is a second issue. `SKS_SEM1` and `SKS_SEM2` have `Q1 = Q3 = 20`, which makes:

```math
IQR = Q_3-Q_1 = 0.
```

The usual fences then collapse to exactly 20, so every value different from 20 is flagged. In this dataset that produces 15 flags for `SKS_SEM1` and 25 for `SKS_SEM2`. Those values are not automatically data errors.

The notebook's statement that outliers are retained “because data are limited” is not enough to justify the decision. A defensible decision would require checking whether extreme values are valid observations, recording errors, or values that are impossible under the academic system.

## 6. The manual information-gain sections are internally inconsistent

The baseline notebook contains two related but different calculations.

One search over candidate thresholds reports:

- `IP_SEM1` threshold ≈ 3.160;
- information gain ≈ 0.1452;
- `IP_SEM1` as the highest-gain feature.

A later calculation uses a fixed threshold of 3.175 for `IP_SEM1`, giving gain ≈ 0.1429, while `IP_SEM2` at 2.840 gives ≈ 0.1432 and is then printed as the selected root feature.

Those are different calculations because the threshold for `IP_SEM1` changed. The balanced notebook also uses a fixed `threshold_model` dictionary rather than deriving those thresholds inside that cell.

The fitted scikit-learn tree is separate again. Its learned tree rules use their own thresholds.

**Consequence:** the manual entropy tables should be presented as demonstrations of entropy/information-gain arithmetic, not as a definitive reconstruction of the fitted tree.

## 7. Hyperparameter tuning is performed on three alternative outer splits

The notebooks create 70:30, 80:20, and 90:10 train-test partitions with the same random seed and stratification. `GridSearchCV` is run independently on each training partition, then the split with the highest CV accuracy is retained.

For the baseline notebook, this selects 70:30:

| Split | CV accuracy | Test accuracy |
|---|---:|---:|
| 70:30 | 79.86% | 68.18% |
| 80:20 | 77.64% | 72.88% |
| 90:10 | 78.26% | 70.00% |

The selection rule uses CV accuracy, not test accuracy, which is preferable to choosing the split directly from its test score.

The remaining problem is that the test sets are not one fixed evaluation set. Comparing final metrics across configurations with different test ratios means the observations and sample sizes differ.

## 8. Resampling is outside the tuning cross-validation

In the balancing notebook, the order is:

1. split the full dataset into train and test;
2. apply `RandomUnderSampler` or SMOTE to the entire training partition;
3. pass the already-resampled training partition to `GridSearchCV`.

The external test partition is untouched. That is good.

The internal cross-validation used by `GridSearchCV` is still problematic for resampling. For SMOTE, synthetic examples are created before the training partition is divided into CV folds, so the sampler can use observations that later appear in a validation fold when it generates synthetic training points. For undersampling, the CV operates on a preselected balanced subset rather than applying the sampling rule separately inside each training fold.

Imbalanced-learn documents resampling-before-validation as a leakage/validation-design pitfall and recommends putting the sampler inside an `imblearn` pipeline so it runs only during `fit` for each training fold.

Source: https://imbalanced-learn.org/stable/common_pitfalls.html

**What should be done in a corrected experiment:** put `SMOTE` or `RandomUnderSampler` inside an `imblearn.pipeline.Pipeline` and pass that pipeline to the hyperparameter search.

## 9. The “best model” step uses test accuracy for model selection

After each strategy has selected its preferred split by CV accuracy, the notebook builds a comparison table from their **test-set** metrics and runs:

```python
best_row = perbandingan.loc[perbandingan["Accuracy"].idxmax()]
```

This chooses random undersampling because its recorded test accuracy is 74.58%.

That is a methodological error if the same result is presented as final generalization performance. The test results are being used to decide which strategy wins. Scikit-learn's model-selection guidance states that test data should remain held out for final evaluation rather than being used to make model choices.

Source: https://scikit-learn.org/stable/modules/cross_validation

There is an additional comparability problem: the undersampling strategy uses an 80:20 split, while the other selected configurations use 70:30. Their test sets contain different numbers of observations.

**Consequence:** 74.58% is a recorded test accuracy, not a defensible unbiased estimate of the performance of a finally selected strategy.

## 10. A better evaluation design would separate selection from final evaluation

No code is changed in this repository package. For a future revision, a defensible design would be:

- define one untouched outer test set once;
- perform all split, balancing, and hyperparameter choices only inside the development data;
- put resampling inside an imbalanced-learn pipeline;
- compare all candidate strategies under the same validation folds and scoring rules;
- choose the strategy without looking at the outer test labels;
- evaluate the chosen pipeline once on the untouched test set.

With only 292 observations, nested cross-validation is another reasonable option if the goal is to estimate the performance of the whole model-selection procedure rather than one arbitrary holdout. Scikit-learn discusses the optimism introduced by non-nested model selection: https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html

## 11. Accuracy is not enough to describe the error pattern

The balancing notebook reports accuracy, weighted precision, weighted recall, weighted F1, class-level classification reports, and ROC-AUC.

For the selected undersampling configuration, the notebook records:

| Actual class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Tepat Waktu | 0.86 | 0.69 | 0.77 | 36 |
| Tidak Tepat Waktu | 0.63 | 0.83 | 0.72 | 23 |

This reveals a trade-off hidden by the single 74.58% accuracy value. The model retrieves a larger share of `Tidak Tepat Waktu` cases than `Tepat Waktu` cases, while its precision for `Tidak Tepat Waktu` is lower.

The project does not define which error is more costly. Without that requirement, there is no evidence that the observed trade-off is desirable.

## 12. `predict_proba` should not be described as calibrated confidence

The interactive cells print class percentages returned by `DecisionTreeClassifier.predict_proba()`.

For scikit-learn decision trees, predicted class probabilities are based on class proportions in the reached leaf. They are not automatically calibrated probabilities of the real-world event.

Source: https://scikit-learn.org/stable/modules/tree.html

A printed result such as `100.00%` therefore should not be interpreted as “100% certainty” that a student will graduate on time.

## 13. Feature importance is descriptive of the fitted tree, not causal evidence

The notebooks use `feature_importances_`, which is impurity-based importance.

The baseline selected tree assigns most recorded importance to `IP_SEM2` (0.650086), followed by `IP_SEM4`, `IP_SEM3`, and `SKS_SEM2`.

This describes how that fitted tree reduced impurity. It does not establish:

- causal influence on graduation time;
- stability across samples;
- institutional importance;
- that a zero importance means a variable has no relationship with the target.

Scikit-learn warns that impurity-based feature importance can be misleading in some settings and documents permutation importance as an alternative diagnostic: https://scikit-learn.org/stable/auto_examples/ensemble/plot_forest_importances.html

Decision trees are also unstable under small changes in the data, which matters with 292 observations. Scikit-learn lists this instability as a known limitation: https://scikit-learn.org/stable/modules/tree.html

## 14. The baseline comparison is useful but limited

The baseline notebook compares the selected decision tree with `DummyClassifier(strategy="most_frequent")` on the same 70:30 test set:

- dummy accuracy: 61.36%;
- decision-tree accuracy: 68.18%.

That establishes that the selected tree scored 6.82 percentage points higher on that holdout.

It does **not** establish that the tree is practically useful, statistically superior, or generalizable to another cohort. No uncertainty interval or repeated outer evaluation is provided.

## 15. Reproducibility is incomplete

The notebooks set `random_state=42` in several model-selection and sampling operations, which helps repeat stochastic steps under the same software environment.

Full reproduction is still blocked because:

- the dataset is not distributable from the evidence available here;
- the notebooks do not record package versions;
- the dataset source and acquisition instructions are not documented;
- Google Colab runtime changes over time;
- blanket `warnings.filterwarnings("ignore")` can hide environment-specific warnings.

`requirements.txt` therefore lists packages but does not invent version pins.

## What can be claimed from the current files

Safe statements:

- the notebooks model the stored on-time-graduation label from eight semester 1–4 IP/SKS features;
- 292 records were loaded;
- the stored class distribution is 178 versus 114;
- the baseline selected configuration recorded 68.18% test accuracy on its 70:30 holdout;
- the balancing notebook recorded 74.58% test accuracy for its selected undersampling configuration on a different 80:20 holdout;
- the current evaluation design does not support declaring that undersampling is generally superior.

Statements that the files do **not** support:

- “C4.5 achieved 74.58% accuracy” as a precise algorithm claim;
- “undersampling is the best method”;
- “the model predicts graduation with 74.58% generalization accuracy”;
- “IP semester 2 determines on-time graduation”;
- “SMOTE is worse than undersampling in general”;
- “the model is ready for deployment.”
