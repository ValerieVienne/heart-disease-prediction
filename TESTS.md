# TESTS.md: heart disease project

What must stay true after any change. Sections A to E are **automated with pytest** in `tests/`. Run them from the project folder:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The tests run the notebook's own code cells, offline, on a cached copy of the dataset (about 2 minutes). Check IDs appear in the test names. They do not check graphs, interpretation text or the saved notebook outputs. When an expected value changes on purpose, update this file and the test in the same commit.

Source of the expected values: `ML Project Checklist learned on the heart disease project.md`.
Tolerance: with the same seed and library versions the numbers should match exactly, and the tests compare at the recorded precision. After a library upgrade, review any failure: allow ±0.005 on AUC and ±0.01 on recall or specificity, and note the new baseline in `DECISIONS.md`.

## A. Data

| ID | Check | Expected | Linked decision |
|----|-------|----------|-----------------|
| A1 | Rows loaded from UCI (id=45) | 303 | D1 |
| A2 | Feature columns in `X` | 13; `num` and `disease` are not among them | D4 |
| A3 | Target share `disease` | 45.9% sick (139), 54.1% healthy (164) | D1 |
| A4 | Missing values | `ca`: 4, `thal`: 2, all others 0 | D5 |
| A5 | Cholesterol = 0 | 0 rows | D5 |

## B. Split

| ID | Check | Expected | Linked decision |
|----|-------|----------|-----------------|
| B1 | Sizes train / validation / test | 183 / 60 / 60 | D7 |
| B2 | Share sick train / validation / test | 45.9% / 45.0% / 46.7% | D7 |
| B3 | Train: sick and healthy | 84 and 99 | D7 |
| B4 | Validation: sick and healthy | 27 and 33 | D7 |
| B5 | The test set is used only as planned | Only the known lines mention `X_test` or `y_test`: split, summaries, imputer check and the single final evaluation of `FINAL_TEST_PLAN.md`. Models and metrics on the unsplit `X`, `y`, `df` are rejected | D8, D31 |
| B6 | Seed | `random_state=42` in both splits and in `StratifiedKFold` | D9 |

## C. Pipeline and leakage

| ID | Check | Expected | Linked decision |
|----|-------|----------|-----------------|
| C1 | Imputer fitted on training data only | Every scored model is a `Pipeline` with the imputer inside. Exceptions: the C2 leakage demo (scored on its own training data on purpose) and the per-sex weight models of step 12 (training data after pipeline preprocessing, never scored) | D10 |
| C2 | Leakage demo still shows leakage | Score with `num` in the features is about 1.0; the real model never uses it | D4 |
| C3 | No gaps after imputing | `pd.DataFrame(X_train_filled).isna().sum().sum() == 0` | D5 |

## D. Results that must not change silently

| ID | Check | Expected |
|----|-------|----------|
| D1 | Always-healthy dummy, validation | accuracy 0.550, recall 0.0, specificity 1.0 |
| D2 | Logistic regression, validation, threshold 0.5 | accuracy 0.817, recall 0.778, specificity 0.848, ROC-AUC 0.917, confusion matrix `[[28, 5], [6, 21]]` |
| D3 | CV ROC-AUC (mean ± std), 183 training patients | logreg 0.886 ± 0.036 · forest (cautious) 0.880 ± 0.026 · forest 0.875 ± 0.027 · XGBoost (cautious) 0.869 ± 0.036 · XGBoost 0.858 ± 0.030 |
| D4 | Out-of-fold, threshold 0.30 | recall 84.5% (71 of 84), specificity 70.7%, 100 patients flagged |
| D5 | Out-of-fold, threshold 0.50 | recall 75.0%, specificity 85.9% |
| D6 | Risk tiers (patients / sick) | low 42 / 5 · medium 41 / 8 · high 100 / 71; totals 183 and 84 |
| D7 | Tier calibration (mean predicted vs share sick) | low 4.3% vs 11.9% · medium 17.5% vs 19.5% · high 74.1% vs 71.0% |
| D8 | By sex, threshold 0.30 | women 63 patients, 16 sick, recall 68.8%, specificity 80.9% · men 120 patients, 68 sick, recall 88.2%, specificity 61.5% |
| D9 | Sex gap uncertainty, threshold 0.30 | 95% recall interval (Wilson): women 44.4% to 85.8%, men 78.5% to 93.9% · Fisher's exact test, two-sided: recall p = 0.116, specificity p = 0.047 |
| D10 | Weights with 95% bootstrap interval excluding zero (2000 resamples, seed 42) | `ca` 1.27 (0.73 to 2.02) · `sex` 0.83 (0.37 to 1.52) · `slope` 0.60 (0.06 to 1.23) · `thal` 0.54 (0.15 to 1.15) · `cp` 0.51 (0.11 to 1.13); all other intervals include zero (`chol` lower bound -0.00) |
| D11 | Odds ratio per real unit · missed patient (row 44) | `sex` 5.8 · `ca` 4.5 · final model 7.7%, out-of-fold 3.5% |
| D12 | Differences women minus men, shared scaling (2000 resamples within each sex, seed 42) | all 12 weight-difference intervals include zero · numeric sick-minus-healthy gaps: only `trestbps` excludes zero, 16.36 (3.74 to 28.58) |
| D13 | Sick patients, women of 16 and men of 68 | `cp` = 4: 13 and 46 · `thal` = 3: 7 and 15 · `exang` = 1: 6 and 36 |
| D14 | Input missing at prediction time, out-of-fold, threshold 0.30 (recall, sick missed of 84) | all inputs 84.5%, 13 · `ca` 73.8%, 22 · `thal` 78.6%, 18 · both 58.3%, 35 · `cp` 90.5%, 8 · `sex` 88.1%, 10 |
| D15 | Retrained models, out-of-fold, threshold 0.30 (pooled AUC, recall, specificity) | all 13: 0.868, 84.5%, 70.7% · without `ca`, `thal`: 0.819, 79.8%, 61.6% · also without stress test: 0.797, 89.3%, 47.5% |
| D16 | AUC difference to the plain model, 5 folds repeated 20 times (seed 42) | one-hot +0.009 (std 0.017; 73 better, 3 equal, 24 worse) · without `ca`, `thal` -0.048 (std 0.039; 12, 1, 87) |
| D17 | Validation AUC change with one input missing, 95% bootstrap interval (2000 resamples, seed 42) | `cp` -0.064 to -0.001 · `thal` -0.062 to +0.001 · `ca` -0.074 to +0.043 · `chol` -0.006 to +0.038 |
| D18 | By age, out-of-fold, threshold 0.30 (recall, specificity, AUC) | under 50: 12/15, 28/36, 0.861 · 50 to 59: 30/36, 27/39, 0.863 · 60 and over: 29/33, 15/24, 0.859 · all pairwise Fisher p ≥ 0.248 |
| D19 | Final-model cross-validation, 243 patients (111 sick, 132 healthy), threshold rule D33 | only 0.30 tried and kept · recall 96/111 · specificity 95/132 · ROC-AUC 0.876 ± 0.039 (mean of folds), 0.885 (pooled) · tiers (patients / sick) low 61 / 6, medium 49 / 9, high 133 / 96 |
| D20 | Dry run of the evaluation code (183-patient model, validation) | reproduces recall 26 of 27 and ROC-AUC 0.917; the D27 filter scores 59 of 60 |
| D21 | **Final test** (243-patient model, threshold 0.30). Reruns check reproducibility only | scored 56 of 60, no score 4 · recall 28/28 (95% 87.9% to 100%) · specificity 17/28 (42.4% to 76.4%) · ROC-AUC 0.944 (0.871 to 0.994) · tiers (patients / sick) low 9 / 0, medium 8 / 0, high 39 / 28 |

## E. Robustness and per-sex results (add to section D after review; E1 to E4 interpreted in checklist section 9, E5 and E6 in section 7)

Source: notebook run of 2026-11-28 (scikit-learn 1.9.1, XGBoost 3.4.1, SHAP 0.54.1, pandas 3.1.0, NumPy 2.5.4). These values do not come from the checklist.

| ID | Check | Expected |
|----|-------|----------|
| E1 | Permutation importance, validation, mean AUC drop (50 repeats, seed 42) | `ca` 0.097 · `cp` 0.035 · `thal` 0.034 · `sex` 0.031 · `exang` 0.011 · `thalach` 0.008 · `slope` 0.008 · `fbs` 0.006 · `trestbps` 0.004 · `restecg` 0.004 · `age` 0.004 · `oldpeak` -0.000 · `chol` -0.011 |
| E2 | One input missing, validation, AUC change from 0.917 | `cp` -0.029 · `thal` -0.026 · `ca` -0.016 · `exang` -0.013 · `sex` -0.012 · `thalach` -0.010 · `restecg` -0.004 · `age` -0.003 · `fbs` -0.003 · `trestbps` -0.002 · `oldpeak` +0.002 · `slope` +0.004 · `chol` +0.013 |
| E3 | Dropped features, CV ROC-AUC (mean ± std) | all 13: 0.886 ± 0.036 · without `ca`, `thal`: 0.820 ± 0.030 · without `ca`, `thal`, `thalach`, `exang`, `oldpeak`, `slope`: 0.796 ± 0.041 |
| E4 | Plain vs one-hot logistic regression, CV ROC-AUC | plain 0.886 ± 0.036 · one-hot 0.896 ± 0.034 · per fold, one-hot minus plain: +0.021, +0.012, +0.006, -0.016, +0.028 |
| E5 | AUC per sex, out-of-fold predictions of the shared model (95% bootstrap interval) | women 0.848 (0.719 to 0.948), 63 patients, 16 sick · men 0.848 (0.775 to 0.915), 120 patients, 68 sick |
| E6 | One model per sex without the `sex` column, 4-fold CV ROC-AUC | women 0.839 ± 0.047 · men 0.837 ± 0.087 |

## I. App (`tests/test_app.py`)

| ID | Check | Expected | Linked decision |
|----|-------|----------|-----------------|
| I1 | Input rules | no score if any of the 13 inputs is missing or invalid; warning outside the training range | D26, D35, D36 |
| I2 | Decision rules | low up to 0.10, medium up to 0.30, high above; flag at 0.30 or higher; the bars add up to the estimate | D33 |
| I3 | Model | the app's model equals the notebook's final model, fitted on 243 patients without test patients; examples match no dataset row | D32, D37 |
| I4 | Numbers shown | the copied results match the notebook | D37 |
| I5 | Screens | starts blank with the disclaimer and no score; an example gives a score; clearing one input removes it; the low tier says low risk does not mean healthy | D19, D28 |
| I6 | Public demo | no way to type or upload data; three made-up profiles covering all tiers, inside the training range; explains why and how to run locally; switching inputs off removes the score | D38 |
| I7 | Public demo model | saved settings equal the notebook's final model and contain no records; same estimates as the full app; reads no data file; needs neither scikit-learn nor the fitting code; four pinned packages | D38 |
| I8 | Full app guard | no input fields unless the address is this computer; no address in the shared config; the app's arithmetic equals the pipeline | D39 |

Chart layout is checked by looking at the app, not by tests.

## F. Hardcoded numbers in the notebook
The notebook code and interpretation cells contain counts such as `/84`, `/99`, "183 training patients" and "5 sick patients in the low tier". If the split, model or tier cutoffs change, update these and the expected values above in the same commit.

## G. Notebook conversion check
After converting the script to a notebook, run it top to bottom and confirm sections B and D match this file exactly. Only the structure may change, not a number.

Result (2026-11-28): passed. The code lines are identical to the script (blank lines aside). The printed output matches the script run, except that two wide tables wrap differently.

## H. Order of work
1. Done: compared the results with sections A to D by hand.
2. Changed (D29): instead of moving loading and splitting into functions, the tests run the notebook cells themselves.
3. Done: sections A to E are pytest tests in `tests/`, using the cached dataset in `tests/data/`.
4. Next, not started: add a CI run (GitHub Actions).
