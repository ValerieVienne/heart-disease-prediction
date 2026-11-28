# Model card: heart disease risk model

> ## ⚠️ Not for medical use
> **This is a portfolio data science project, not a medical device or clinical tool. Do not use it for diagnosis, treatment or any decision about a person's health.**
> The interpretations are based on this dataset and were developed with the help of AI (Claude, by Anthropic). **No doctor or other medical professional has validated them.** Before any real-life application or product, medical professionals would have to validate and refine the work. That alone would not be enough: validation on new patient data and the applicable legal and regulatory approvals would also be needed.
> If you are worried about your health, talk to a medical professional.

## Model details

| Item | Description |
|---|---|
| Author | [Valerie Vienne](https://github.com/ValerieVienne), with AI assistance |
| Date | November 2026 |
| Type | Logistic regression for two classes, with library default regularisation (`max_iter=1000`) |
| Preprocessing | Missing values filled with the most frequent training value, then standard scaling, in one scikit-learn pipeline |
| Output | A score between 0 and 1, treated as the predicted probability of disease, plus a flag and a risk tier |
| Software | Python 3.12, scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.1.0 (final test run) |
| Where it is | Defined and fitted in [the notebook](heart_disease_data_exploration.ipynb), sections 13 and 14. A [full app](app.py) for your own computer refits the same model. An examples-only [public demo](https://heart-disease-prediction-7bwrv8zrvh3fwggqsqekfp.streamlit.app/) uses [saved averages and weights](demo/model_parameters.json), with no patient records. Tests check that both match |

### Decision rules

| Rule | Value |
|---|---|
| Flag | Probability **0.30 or higher** |
| Low tier | Up to 0.10 |
| Medium tier | Above 0.10, up to 0.30 |
| High tier | Above 0.30 |
| Any of the 13 inputs missing or invalid | **No score** in the app; the inputs are named (D26, D35) |
| A number outside the training range | The app shows the estimate with a warning that it is unreliable (D36) |

A probability of exactly 0.30 is flagged and falls in the medium tier. The pipeline itself would fill any missing value automatically, so the app applies the input rules before calling the model. Anyone using the model another way must do the same.

## Intended use

- **Intended here:** to demonstrate model evaluation, explainability and robustness testing in a portfolio.
- **Hypothetical use case behind the design:** decision support for triage of patients referred to a cardiology clinic, after the required test results are available. This describes the design question; it is **not an approved or validated use**.

### Out of scope

- Any real medical decision.
- Self-diagnosis or screening of the general population.
- Deciding who should receive the clinical tests that the model needs as inputs.
- Predicting heart attacks or any heart problem other than the target below.

## Target

`disease = num > 0`. In the dataset documentation, `num` is the angiographic disease status: 0 means less than 50% diameter narrowing; higher values indicate disease, with more than 50% narrowing in a major vessel.

## Inputs

All 13 are used. Codes follow the dataset documentation.

| Name | Meaning |
|---|---|
| `age` | Age in years |
| `sex` | 0 = female, 1 = male |
| `cp` | Chest pain type: 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 asymptomatic |
| `trestbps` | Resting blood pressure on admission (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar above 120 mg/dl: 1 yes, 0 no |
| `restecg` | Resting ECG: 0 normal, 1 ST-T wave abnormality, 2 probable or definite left ventricular hypertrophy |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina: 1 yes, 0 no |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of the peak exercise ST segment: 1 up, 2 flat, 3 down |
| `ca` | Number of major vessels (0 to 3) coloured by fluoroscopy |
| `thal` | 3 normal, 6 fixed defect, 7 reversible defect |

The category codes `cp`, `restecg`, `slope` and `thal` are used as ordinary numbers, which assumes equal steps between codes.

## Data

- **Source:** [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), Cleveland subset, 303 patients, 1989. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. [doi:10.24432/C52P4X](https://doi.org/10.24432/C52P4X). CC BY 4.0.
- **Population:** patients referred to cardiology clinics. 45.9% have disease.
- **Final model training data:** 243 patients (111 with disease, 132 without).
- **Test data:** 60 patients held out by a stratified split (seed 42), of which 56 were scored.
- **Missing values:** only `ca` and `thal`, in 6 of the 303 patients.
- **Representation:** few women. In the 183-patient development training set, 63 were women (16 with disease) and 120 were men (68 with disease).

## Performance

### Final test (the final model)

Threshold 0.30. **56 of 60 test patients scored** (28 with and 28 without disease); 4 got no score because `ca` or `thal` was missing. Run following a [plan](FINAL_TEST_PLAN.md) committed beforehand, with no deviations from the amended plan.

| Measure | Result | 95% interval |
|---|---|---|
| Recall (sensitivity) | 100% (28 of 28) | 87.9% to 100% |
| Specificity | 60.7% (17 of 28) | 42.4% to 76.4% |
| ROC-AUC | 0.944 | 0.871 to 0.994 |

Confusion matrix: 17 true negatives, 11 false positives, 0 false negatives, 28 true positives. 39 of 56 patients were flagged. Accuracy was 80.4%, against 50.0% for always predicting "healthy". Mean predicted probability was 56.7%; 50.0% had disease.

| Tier | Patients | With disease (95% interval) | Mean predicted |
|---|---|---|---|
| Low | 9 | 0 (0% to 29.9%) | 4.4% |
| Medium | 8 | 0 (0% to 32.4%) | 17.8% |
| High | 39 | 28 = 71.8% (56.2% to 83.5%) | 76.8% |

**Reading these results:**

- **100% recall does not mean the model misses nobody.** The interval goes down to 87.9%.
- At this threshold, high recall came with many false alarms: 11 of 28 patients without disease were flagged.
- No disease was observed in the low and medium tiers, but these groups are too small to show zero risk.
- The test set was **not completely unseen**: the initial exploration used all 303 patients and showed the diagnosis of those with missing `ca` or `thal`.
- The plan was [amended before any test scoring](FINAL_TEST_PLAN.md#10-deviations-and-amendments): final training changed from 183 to 243 patients and a threshold rule was added. Earlier validation and cross-validation results were known then.
- This is a small internal test. **It is not external or clinical validation.**
- The test set is now used. Any changed model needs new data for an independent estimate.

### Cross-validation before the test (243 patients)

| Measure | Result |
|---|---|
| Recall at 0.30 | 86.5% (96 of 111) |
| Specificity at 0.30 | 72.0% (95 of 132) |
| ROC-AUC | 0.876 (mean of 5 folds); 0.885 (pooled) |
| With disease: low, medium, high tier | 9.8% (6 of 61), 18.4% (9 of 49), 72.2% (96 of 133) |

These may be optimistic, because the same predictions were used to apply the threshold rule. The rule kept 0.30 if recall was at least 80%, a project choice that is not a medical target. **15 of 111 patients with disease were missed.** The low tier was underestimated: about 5% predicted against 9.8% observed.

The test recall is higher than this cross-validation value, which lies below the test interval. The test cannot tell why. The other values above are compatible with the test intervals, which does not show that performance is equal.

## Analyses of the development model

**Everything in this section comes from the earlier model developed on 183 training patients** (or fitted on parts of them). It was not rerun for the final 243-patient model.

### Subgroups (out-of-fold, threshold 0.30)

| Group | Patients / with disease | Recall | Specificity |
|---|---|---|---|
| Women | 63 / 16 | 68.8% | 80.9% |
| Men | 120 / 68 | 88.2% | 61.5% |
| Under 50 | 51 / 15 | 80.0% | 77.8% |
| 50 to 59 | 75 / 36 | 83.3% | 69.2% |
| 60 and over | 57 / 33 | 87.9% | 62.5% |

- **Sex:** the 95% recall intervals are 44.4% to 85.8% for women and 78.5% to 93.9% for men. The recall gap is not statistically significant (Fisher p = 0.116), which does not show equal performance. The specificity difference is borderline (p = 0.047).
- **Age:** no difference is established, which does not show equal performance.
- The final test reports **no subgroup results**, because the groups are too small.
- Other groups, such as ethnicity, were not analysed; the 13 inputs include no such information.

### What the model relies on

- The weights whose bootstrap intervals clearly excluded zero: `ca`, `sex`, `slope`, `thal` and `cp`.
- With other inputs equal, the model's odds were about 5.8 times higher for men than women and about 4.5 times higher per additional coloured vessel.
- Asymptomatic chest pain got the highest chest pain contribution. This probably reflects who was referred for testing.
- Smaller weights, including negative ones for `age` and `fbs`, were too uncertain to interpret.
- Explanations describe the model, **not causes of disease**.

### Robustness to missing test results (out-of-fold, threshold 0.30)

| Inputs | Recall | Specificity | With disease missed (of 84) |
|---|---|---|---|
| All available | 84.5% | 70.7% | 13 |
| `ca` filled automatically | 73.8% | 79.8% | 22 |
| `thal` filled automatically | 78.6% | 75.8% | 18 |
| Both filled automatically | **58.3%** | 84.8% | **35** |

This removed the inputs for every patient. It is why no score should be given without `ca` and `thal`. A reduced model without them is not used: it would need its own threshold, tiers and validation. Filling in other missing inputs was not checked well enough to rely on it, so the app requires all 13.

## Limitations and risks

| Limitation | Possible harm |
|---|---|
| Missed cases | A person with disease could be falsely reassured. "Low risk" does not mean "healthy" |
| Many false alarms | Unnecessary worry and further testing |
| Few women | Performance may differ by sex |
| Referred population | Probabilities and patterns may not apply elsewhere |
| Old data from one subset | Measurement and clinical practice may differ today |
| Scores only with `ca` and `thal` | No help before these results exist; the test results describe only patients who had them |
| Probabilities from small samples | A single probability can look more precise than it is |
| Repeated exploration | Isolated development findings may be due to chance |
| No clinical review | The target, inputs, thresholds and interpretations may be inappropriate for practice |

## Before any real-world use

At least: validation and refinement by medical professionals; validation on new, larger and recent data from the intended setting, including enough women and other relevant groups; checking that every input is available at decision time; implemented and tested input rules; monitoring; and legal, privacy and medical-device regulatory review.

## Reproducing the results

```powershell
pip install -r requirements.txt
python -m pytest
```

The tests run the notebook offline on a cached copy of the data and compare results with [TESTS.md](TESTS.md). Rerunning the final test cell checks reproducibility; it is not a new evaluation. `requirements.txt` sets minimum versions, so other versions may give slightly different numbers.
