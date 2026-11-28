# TESTS.md: heart disease project

What must stay true after any change. Right now these are **manual checks**: run the notebook and compare printed numbers with the "Expected" column. Later they become pytest tests (see the end).

Source of the expected values: `ML Project Checklist learned on the heart disease project.md`.
Tolerance: with the same seed and library versions the numbers should match exactly. After a library upgrade, allow ±0.005 on AUC and ±0.01 on recall or specificity, and note the new baseline in `DECISIONS.md`.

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
| B5 | The test set is not scored | No `.score`, `.predict`, `cross_val_*` or metric call uses `X_test` or `y_test` (search the notebook) | D8 |
| B6 | Seed | `random_state=42` in both splits and in `StratifiedKFold` | D9 |

## C. Pipeline and leakage

| ID | Check | Expected | Linked decision |
|----|-------|----------|-----------------|
| C1 | Imputer fitted on training data only | Every scored model is a `Pipeline` with the imputer inside | D10 |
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

## E. Results not yet written down (fill in, then add to section D)
- Permutation importance and missing-input AUC changes.
- CV AUC for "without ca and thal" and "without ca, thal and the stress test".
- Plain versus one-hot logistic regression (CV AUC).
- Own-model AUC per sex.

## F. Hardcoded numbers in the notebook
The notebook code and interpretation cells contain counts such as `/84`, `/99`, "183 training patients" and "5 sick patients in the low tier". If the split, model or tier cutoffs change, update these and the expected values above in the same commit.

## G. Notebook conversion check
After converting the script to a notebook, run it top to bottom and confirm sections B and D match this file exactly. Only the structure may change, not a number.

Result (2026-11-28): passed. The code lines are identical to the script (blank lines aside). The printed output matches the script run, except that two wide tables wrap differently.

## H. Order of work
1. Run the script, compare with A to D by hand, tick or fix.
2. Move the data loading and split into functions so they can be tested without plots.
3. Turn sections A to D into pytest tests in a `tests/` folder, using a cached copy of the dataset so tests do not need network access.
4. Add a CI run (GitHub Actions) once the tests pass locally.
