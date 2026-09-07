# On-Time Graduation Classification with Decision Trees

This repository contains two Jupyter notebooks for binary classification of **on-time graduation** from first- through fourth-semester academic records. The target stored in the notebooks is `LABEL_KELULUSAN`: `Tepat Waktu` when `JUMLAH_SEMESTER <= 8`, otherwise `Tidak Tepat Waktu`. Both notebooks verify that this rule agrees with all 292 stored labels.

The public description is deliberately narrower than the wording inside the notebooks. The estimator used is `sklearn.tree.DecisionTreeClassifier(criterion="entropy")`. Scikit-learn documents its tree implementation as an optimized CART implementation; setting the split criterion to entropy does **not** turn it into Quinlan's C4.5 algorithm. For that reason, this repository is named after the estimator that was actually run, not “C4.5.” See the [scikit-learn decision-tree documentation](https://scikit-learn.org/stable/modules/tree.html#tree-algorithms-id3-c4-5-c5-0-and-cart).

## What is in the two notebooks

| Notebook | What it does |
|---|---|
| `01_decision_tree_baseline.ipynb` | Loads the dataset, validates the target, inspects feature distributions, computes manual entropy/information-gain examples, tunes a single entropy-based decision tree across 70:30, 80:20, and 90:10 train-test splits, compares the selected configuration with a most-frequent dummy classifier, and reports classification metrics, ROC-AUC, learning curves, tree structure, rules, and impurity-based feature importance. |
| `02_class_balance_experiments.ipynb` | Repeats the same task while comparing four training strategies: no balancing, `RandomUnderSampler`, SMOTE, and `class_weight="balanced"`. It records the split selected by cross-validation for each strategy and then compares their test-set metrics. |

The notebooks use eight predictors:

`IP_SEM1`, `IP_SEM2`, `IP_SEM3`, `IP_SEM4`, `SKS_SEM1`, `SKS_SEM2`, `SKS_SEM3`, and `SKS_SEM4`.

The loaded Excel file has **292 rows and 18 columns**. The target distribution recorded in both notebooks is:

| Class | Count | Share |
|---|---:|---:|
| Tepat Waktu | 178 | 60.96% |
| Tidak Tepat Waktu | 114 | 39.04% |

The majority-to-minority ratio is about **1.56:1**. That is a real class skew, but the notebooks do not establish that resampling is required. Whether balancing helps must be judged from a valid evaluation procedure and the error costs of the application, not from the class counts alone.

## Entropy and information gain

The notebooks contain a manual entropy calculation. For a node \(S\) with class proportions \(p_k\),

```math
H(S)=-\sum_k p_k \log_2 p_k
```

and the information gain for a binary split into \(S_L\) and \(S_R\) is

```math
IG(S)=H(S)-\frac{|S_L|}{|S|}H(S_L)-\frac{|S_R|}{|S|}H(S_R).
```

These formulas explain the manual calculations in the notebooks. They should not be read as proof that the fitted scikit-learn estimator is C4.5. Scikit-learn describes `criterion="entropy"` as an information-gain split criterion inside its CART implementation: [DecisionTreeClassifier documentation](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html).

There is also an internal inconsistency in the baseline notebook's manual information-gain sections. One search over candidate thresholds reports `IP_SEM1` at approximately 3.160 with information gain 0.1452, while a later table uses a fixed `IP_SEM1` threshold of 3.175 and ranks `IP_SEM2` at 2.840 slightly higher. The trained final tree is a separate object and uses its own learned thresholds. These manual tables therefore should be treated as demonstrations, not as a single definitive statement of the fitted tree's root rule.

## Recorded model results

The baseline notebook selects the 70:30 split by the highest cross-validation accuracy among its three candidate splits.

| Evaluation | Recorded value |
|---|---:|
| 10-fold CV accuracy | 79.86% |
| CV standard deviation | 11.05 percentage points |
| Test accuracy | 68.18% |
| Weighted precision | 67.44% |
| Weighted recall | 68.18% |
| Weighted F1 | 67.48% |
| ROC-AUC | 65.50% |
| Most-frequent dummy accuracy on the same test set | 61.36% |

The balancing notebook records the following selected configuration for each training strategy:

| Strategy | Selected split | Test n | Accuracy | Weighted F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| No balancing | 70:30 | 88 | 68.18% | 67.48% | 65.50% |
| Random undersampling | 80:20 | 59 | 74.58% | 74.89% | 79.11% |
| SMOTE | 70:30 | 88 | 60.23% | 60.33% | 66.72% |
| Class weight | 70:30 | 88 | 68.18% | 68.18% | 72.00% |

Those numbers are outputs from the notebooks. They are **not** sufficient to conclude that random undersampling is the best strategy.

Three design choices block that conclusion:

1. The strategies are compared on different final test sets because their selected train-test ratios differ.
2. The notebook later chooses the “best model” from test accuracy. Once a test set is used to choose among candidate models, it is no longer an untouched final evaluation set. Scikit-learn explicitly warns that test data should not be used to make model choices: [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation).
3. For SMOTE and random undersampling, resampling occurs on the full training partition **before** `GridSearchCV` creates its internal folds. The external test partition is left untouched, but the tuning cross-validation is not constructed with the sampler inside each fold. Imbalanced-learn recommends placing resampling in a pipeline so sampling is performed only on the training portion of each fold: [Common pitfalls and recommended practices](https://imbalanced-learn.org/stable/common_pitfalls.html).

SMOTE itself creates synthetic minority examples rather than duplicating existing minority rows; the original method is described by Chawla et al. (2002), [doi:10.1613/jair.953](https://doi.org/10.1613/jair.953).

A fuller audit is in [`METHODOLOGY.md`](METHODOLOGY.md).

## Data and publication limits

The dataset is **not included** in this repository structure. The notebooks do not document a public source, license, collection protocol, or permission for redistribution.

The saved notebook outputs contain student identifiers, including `NIM` and `NAMA`, because `dataset.head()` was executed before the files were uploaded here. That is a direct privacy problem for a public GitHub repository. **Do not publish the notebooks as-is until identifying outputs have been cleared or replaced with non-identifying output.** This warning concerns saved notebook output; the notebook code itself is left unchanged in this package.

The notebooks also do not check missing values or duplicate rows before model fitting. The available outputs therefore do not establish that the 292 records are complete and unique.

## Running the notebooks

The files were written for Google Colab. Both use `google.colab.files.upload()` to request the Excel dataset interactively. Run the notebook cells in order and provide the authorized dataset when prompted.

The second notebook writes temporary `.pkl` and `.png` files during execution. They are generated artifacts and are excluded by `.gitignore`.

Package versions were not recorded in the notebooks, so exact environment reproduction is not currently possible. `requirements.txt` lists the directly used third-party packages without inventing version numbers.

## Repository structure

```text
on-time-graduation-decision-tree-classification/
├── notebooks/
│   ├── 01_decision_tree_baseline.ipynb
│   └── 02_class_balance_experiments.ipynb
├── README.md
├── METHODOLOGY.md
├── requirements.txt
└── .gitignore
```

No `data/`, `models/`, `reports/`, or `assets/` directory is added. The dataset cannot be assumed publishable, model files are generated during notebook execution, and the figures already exist as notebook outputs or generated PNG files.

## References

- Scikit-learn developers. **Decision Trees**. https://scikit-learn.org/stable/modules/tree.html
- Scikit-learn developers. **DecisionTreeClassifier**. https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
- Scikit-learn developers. **Cross-validation: evaluating estimator performance**. https://scikit-learn.org/stable/modules/cross_validation
- Imbalanced-learn developers. **Common pitfalls and recommended practices**. https://imbalanced-learn.org/stable/common_pitfalls.html
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). **SMOTE: Synthetic Minority Over-sampling Technique**. *Journal of Artificial Intelligence Research, 16*, 321–357. https://doi.org/10.1613/jair.953
