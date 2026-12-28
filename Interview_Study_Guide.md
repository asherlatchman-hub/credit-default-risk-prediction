# Credit Default Risk Prediction — Barclays Interview Study Guide

## What you are building

A binary classification project: whether a customer defaults next month (1) or does not (0). It uses 30,000 real historical credit-card records from Taiwan, not Barclays customer data. The financial predictors comprise credit limit, payment status, bill amounts and repayment amounts across six months. The project compares two learned models with a dummy baseline.

**Important:** ChatGPT created and ran the initial implementation. Do not say you built it independently unless that truthfully describes your later contribution. Rerun, explain, modify and document your own work first.

## Understand the workflow

1. **Load and validate:** read the original Excel workbook with pandas; check 30,000 rows, 25 columns, binary target, no missing values and unique IDs. There are 6,636 defaults (22.12%).
2. **Prevent leakage:** use only historical financial predictors, exclude ID and the future label, exclude demographic features from inputs; separate training, validation and test sets. Stratification preserves class proportions.
3. **Explore training data:** inspect class balance and the relationship between latest repayment status and observed default.
4. **Train:** fit logistic regression and random forest on training data only. Logistic regression receives standardised features; the pipeline fits the scaler on training data, never the validation/test data.
5. **Validate:** choose the model by average precision, then choose an illustrative review threshold using 5 × FN + FP on validation data. Keep both choices fixed for the test run.
6. **Test:** calculate multiple metrics on previously unseen records. Quantify errors and report calibration curves and Brier scores.
7. **Explain and challenge:** permutation importance shows predictive associations; group audits explore differences in errors without claiming a fairness guarantee.

## Metrics you must know

| Metric | Meaning |
|---|---|
| Accuracy | Correct predictions / all predictions; misleading for imbalanced outcomes. |
| Precision | TP / (TP + FP); of the accounts flagged for review, how many defaulted? |
| Recall | TP / (TP + FN); of actual defaults, how many were flagged? |
| F1 | Harmonic mean of precision and recall. |
| ROC-AUC | Probability a randomly picked default is ranked above a randomly picked non-default, with ties counted half. |
| Average precision | Weighted summary of precision across recall increases; random-ranking baseline here is about 0.221. |
| Brier score | Mean squared error between predicted probability and binary outcome; smaller is better. |

## Real results to be able to explain

- Baseline accuracy: 77.9%, yet no defaults identified at 0.50.
- Logistic regression: test ROC-AUC 0.708, AP 0.493, recall 25.2% at 0.50.
- Random forest: test ROC-AUC 0.776, AP 0.552, recall 35.1% at 0.50; chosen on validation AP, not test results.
- Lower the random forest review threshold to 0.15, determined on validation: recall 77.0%, precision 35.1%; 1,022/1,327 defaults identified.
- This creates 1,890 false alerts versus 235 at 0.50, increasing review workload.
- Latest repayment status PAY_0 leads validation permutation importance. This is predictive association, not causality.

## Common technical interview questions

**Why logistic regression?** It is a strong, relatively interpretable binary classification benchmark. It models log-odds as a linear combination of inputs. Standardisation helps with scale and optimisation.

**Why random forest?** It aggregates decision trees trained with randomness and can model nonlinear effects and interactions. Averaging generally reduces variance compared with one tree. It is less directly interpretable than logistic regression and can overfit if too complex.

**What does threshold mean?** It converts predicted scores into an alert. Lowering the cutoff labels more accounts as high risk, often improving recall while reducing precision. A 0.15 alert does not mean decline a loan.

**Why not select the model on the test set?** The test set is intended to provide an honest final estimate. Using it for decisions would make the estimate optimistically biased.

**Does AUC 0.776 mean 77.6% accuracy?** No. It is a ranking statistic; accuracy at 0.50 is 81.7%.

**What is calibration?** If a set of accounts is predicted to have a 20% risk, approximately 20% should default if probabilities are well calibrated. Ranking and calibration are different; a well-ranked model can be poorly calibrated.

**Why use average precision?** Defaults are the minority class. AP focuses on precision at different recall levels, helping assess the positive class without the large number of true negatives dominating accuracy.

**Why UK banking limitations?** These are historical Taiwan accounts; customer behaviour, economic context and default definitions may differ. Modern UK data, temporal validation, monitoring, consumer outcomes, calibration and approval processes are needed. The project does not implement Barclays policy or evaluate regulatory compliance.

**Is dropping sex and age sufficient for fairness?** No. Other variables may proxy demographics. Compare errors and review rates carefully, account for sample sizes, and use suitable governance and additional data before making any decision.

**What improvement would you make?** Test on later periods or a representative external sample, tune candidate hyperparameters using training-only cross-validation, calibrate scores without test leakage, and validate threshold economics and operational capacity.

## Your own practical tasks (complete before claiming ownership)

- [ ] Extract the repository and run the notebook from top to bottom; confirm the six test rows match the recorded outputs.
- [ ] Explain train/validation/test roles without reading the guide.
- [ ] Recalculate recall, precision and cost of the random forest at 0.15 from TP=1,022, FP=1,890, FN=305, TN=2,783.
- [ ] Experiment with a different illustrative cost ratio using validation only. Record the new chosen threshold and resulting trade-offs. Do not repeatedly tune on the test data.
- [ ] Add a training-only experiment or cross-validation with a new feature: credit utilisation (current billed amount / credit limit); justify handling of negative balances and avoid future information.
- [ ] Document what you personally changed, why and what happened. Keep baseline results separate from new experiments.
- [ ] Practise the answers above aloud and commit your reviewed code to your own GitHub repository.

## Honest application wording

Before completing the above review:
“I am developing a credit default prediction portfolio project with support, comparing logistic regression and random forest using the public UCI credit-card dataset. I am working through the model evaluation and the trade-offs between identifying defaults and false review alerts.”

After you have personally rerun, understood and extended the project (adapt to what you actually did):
“Built and evaluated a Python credit-risk classification project using 30,000 historical UCI credit-card records, comparing logistic regression and random forest on a stratified held-out test set. The random forest achieved ROC-AUC 0.776 and average precision 0.552 in the baseline implementation; I investigated threshold trade-offs and model limitations.”

Potential CV bullets, only after confirming that these accurately represent your own contribution:
- Developed and evaluated supervised classification models in Python and scikit-learn using 30,000 historical credit-card records; compared logistic regression and random forest with a stratified holdout.
- Evaluated ROC-AUC, average precision and confusion matrices; investigated a validation-selected review threshold that increased default recall from 35.1% to 77.0% in the baseline implementation, while quantifying the increase in false alerts.

If you change any part of the pipeline, report your own measured results appropriately rather than reusing baseline figures blindly.
