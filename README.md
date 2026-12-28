# Credit Default Risk Prediction

A reproducible supervised machine learning case study for a banking data science portfolio. **Independent educational project; not affiliated with Barclays or a production credit decision system.**

## Business problem

Rank credit-card accounts by likelihood of next-month default and explore the trade-off between missed defaults and unnecessary manual review alerts. The aim is to compare a transparent linear benchmark with a nonlinear ensemble, rather than maximise accuracy in isolation.

## Results

Test set: 6,000 previously held-out observations, including 1,327 defaults. Scores below are actual outputs from the reproducible run.

| Model (threshold 0.50) | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior-only baseline | 77.9% | 0.0% | 0.0% | 0.000 | 0.500 | 0.221 | 0.172 |
| Logistic regression | 81.1% | 69.8% | 25.2% | 0.371 | 0.708 | 0.493 | 0.147 |
| Random forest | 81.7% | 66.5% | 35.1% | 0.460 | 0.776 | 0.552 | 0.135 |

Random forest was selected **before** test evaluation, using validation average precision (0.552 vs 0.495). The test confirms improved ranking and lower Brier error; neither result proves production readiness.

![Held-out ROC, precision-recall and calibration](figures/03_test_curves.png)

### Threshold sensitivity

The validation set chose a threshold of 0.15 for random forest under an illustrative 5:1 missed-default versus false-alert cost. Applying the frozen threshold to the test set:

| Metric | 0.50 | 0.15 |
|---|---:|---:|
| Defaults identified | 466 | 1,022 |
| Defaults missed | 861 | 305 |
| False review alerts | 235 | 1,890 |
| Recall | 35.1% | 77.0% |
| Precision | 66.5% | 35.1% |
| Alert volume | 701 | 2,912 |
| Illustrative cost units | 4,540 | 3,415 |

The lower threshold finds 556 additional defaults but creates 1,655 additional false alerts. Under the assumed cost ratio this reduces illustrative cost by 24.8%. The ratio is hypothetical; it is neither measured monetary loss nor a Barclays operational target. A real bank would need costs, capacity, affordability, consumer protection, calibration and appropriate governance.

![Threshold trade-off](figures/04_confusion_matrices.png)

### Interpretation and responsible modelling

The most important validation feature by permutation importance was the most recent repayment code (PAY_0), with average precision dropping about 0.186 when shuffled. This is an association, not proof of a causal driver, and correlated features can share predictive information.

![Feature importance](figures/05_feature_importance.png)

Model inputs exclude ID, sex, age, marital status and education. The held-out descriptive audit shows review, recall and false-positive rates vary by age band and sex code. Excluding demographic inputs does not eliminate proxy effects or prove fairness. The 60+ age group contains only 76 test observations, of which 23 defaulted, so its group estimates are especially uncertain.

## Approach

- Original UCI credit-card default dataset: 30,000 historical Taiwan records, 23 potential predictors; 19 financial predictors used.
- Integrity checks on shape, missing observations, unique IDs and target labels.
- Stratified 60/20/20 training/validation/test split (18,000/6,000/6,000; seed 42).
- Training-only exploratory analysis; logistic regression with training-fitted StandardScaler pipeline, fixed random forest (250 trees, depth 12, 20 minimum samples per leaf) and prior-only baseline.
- Model selection on validation AP; illustrative thresholds selected on validation data alone.
- Holdout evaluation using accuracy, precision, recall, F1, ROC-AUC, average precision, Brier score, confusion matrices and reliability curves.
- Validation permutation importance and held-out descriptive group audit.

## Run it locally

Python 3.12 recommended. From the extracted repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python credit_risk.py
python -m unittest discover -s tests -v
jupyter notebook Credit_Default_Prediction.ipynb
```

The original spreadsheet is included under data/ with attribution. If missing, the script retrieves it from UCI. For Google Colab, upload the notebook, install dependencies using its optional setup cell and run the analysis cells in order. Files will appear in Colab's runtime working directory.

The notebook contains actual executed outputs and chart images. To rebuild it from the exact Python analysis script, run `python build_notebook.py`. The CSV outputs, plots and data fingerprint are reproducible subject to package versions and small implementation differences.

## Repository structure

- `Credit_Default_Prediction.ipynb`: executed end-to-end annotated notebook.
- `credit_risk.py`: reproducible analysis.
- `build_notebook.py`: creates the executed notebook from the analysis code.
- `data/`: original workbook and attribution.
- `results/`: test/validation scores, thresholds, feature importance, audit and run logs.
- `figures/`: five reproducible analysis figures.
- `tests/`: output integrity tests.
- `Interview_Study_Guide.md`: explanations and hands-on review tasks.
- `requirements.txt`: pinned core dependencies.

## Limitations

This is a historical, single-market, one-period dataset (Taiwan, 2005), not current UK banking data. The random split is not a prospective temporal test. No external validation, causal analysis, production probability calibration, economic cost modelling or full fairness assessment was performed. Default probability is not necessarily calibrated and no lending decisions should be made from these outputs. Hyperparameters were fixed; future improvements could use nested or time-aware cross-validation, feature engineering, calibrated probabilities and an independently collected test set.

## Data citation

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H — CC BY 4.0. Original data included unchanged. See data/README.md.

## Development and Contributions

I produced the credit risk modelling pipeline in Google Colab and extended the analysis by introducing a gradient boosting classifier, comparing predictive performance across three machine learning algorithms.

## Gradient Boosting Experiment

After reproducing the original analysis in Google Colab, I extended the notebook by introducing a histogram-based gradient boosting classifier.

My objective was to determine whether an alternative ensemble algorithm could outperform the random forest.

| Model | Validation ROC-AUC | Average Precision |
|---|---:|---:|
| Random Forest | 0.7864 | 0.5524 |
| Gradient Boosting | 0.7740 | 0.5425 |
| Logistic Regression | 0.7190 | 0.4946 |

I retained random forest because it achieved the highest validation average precision. This experiment demonstrated why model selection should be based on measured performance rather than algorithmic complexity.

The updated notebook contains my guided extension, while the original Python script and exported results preserve the baseline experiment. The test set was reused for exploratory comparison, so further independent testing would be needed.
