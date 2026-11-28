# FINAL_TEST_PLAN.md: heart disease project

The plan for the final test-set evaluation (FEATURES step 14), written **before any model is scored on the test set**.

**Status: approved by the author on 2026-11-28, before any test-set scoring.** The plan is frozen: later departures go in section 10. Its Git commit is the record that it came first.

## 1. Question

How well does the chosen model, with the chosen threshold and risk tiers, perform on patients that were not used to fit it or to choose it?

This is an internal test on the same dataset. It is not external or clinical validation.

## 2. What is already known about the test patients

The test set has not been used to score any model, but **it is not completely unseen**:

- The initial data exploration used all 303 patients, including those later assigned to the test set: group averages, box plots, disease shares by sex and chest pain type, and value counts.
- That exploration printed the six patients with a missing `ca` or `thal`, **with their diagnosis**. This includes the test patients among them.
- The split cells show the test set's size (60), disease share (46.7%) and number of missing values (4), and impute its gaps without scoring a model.

These facts must be reported with the final results.

## 3. Frozen model and decision rules

| Item | Fixed value |
|---|---|
| Model | Pipeline: most-frequent imputer, standard scaler, `LogisticRegression(max_iter=1000)` with library defaults otherwise |
| Features | All 13; `num` and `disease` excluded |
| Training data | **`X_train`, `y_train` only (183 patients).** Not refitted with the validation patients (D30) |
| Flag | Probability **0.30 or higher** |
| Risk tiers | `pd.cut(p, bins=[0, 0.10, 0.30, 1], include_lowest=True)`: low up to 0.10, medium above 0.10 up to 0.30, high above 0.30 |
| Boundary | A probability of exactly 0.30 counts as flagged and as medium tier, as in the existing code |

**Why 183 and not 243:** the threshold, tiers and checks come from models developed on the 183 training patients. Adding the 60 validation patients would give the model more data, but would change it without a separate check of the threshold and tiers.

## 4. Who is scored (D27)

- Only test patients with **both** `ca` and `thal` are scored.
- Report how many of the 60 get no score. They are left out of every performance measure and get no imputed score.
- The results therefore describe only patients with both values.
- If any other feature is missing in a test patient, stop before scoring and record a deviation. None is expected: in the full data, only `ca` and `thal` have gaps.

## 5. What is reported

All of the following, whatever the values are.

**Main results**

| Measure | Uncertainty |
|---|---|
| Recall at 0.30, with counts | 95% Wilson interval |
| Specificity at 0.30, with counts | 95% Wilson interval |
| ROC-AUC | 95% percentile bootstrap interval: 2000 resamples of the scored patients, seed 42; resamples with only one class are redrawn |

**Supporting results**

- Number scored, number sick and healthy among them, and number with no score.
- Confusion matrix and share of patients flagged.
- Per tier: patients, sick patients, share sick with a 95% Wilson interval, and mean predicted probability.
- Overall mean predicted probability next to the share sick.
- For context, an always-healthy rule on the same patients (accuracy, recall, specificity), and the model's accuracy.

**Not reported:** results by sex or age (the groups are too small), other thresholds, other models, or a reduced model.

## 6. Reference values from development

Written here so the comparison is fixed in advance. They come from cross-validation on the 183 training patients. Those models were fitted on parts of the 183, and gaps were filled in, so the comparison is only approximate.

| Measure | Development value |
|---|---|
| Recall at 0.30 | 84.5% (71 of 84) |
| Specificity at 0.30 | 70.7% |
| ROC-AUC | 0.886 (mean of 5 folds); 0.868 (pooled out-of-fold predictions) |
| Share sick: low, medium, high tier | 11.9%, 19.5%, 71.0% |

The validation AUC of 0.917 is not used as a reference: it comes from only 60 patients.

## 7. How the results will be read

- **Expect wide uncertainty.** At most 60 patients are scored, with at most 28 sick. A recall interval can easily span 25 to 30 percentage points.
- **No pass or fail line.** The result is an estimate, not a certification.
- If a development value lies inside the test interval, say the test result is **compatible** with it. This does not show that performance is equal or good enough.
- If it lies outside, report the difference plainly, including which direction it goes. Do not explain it away.
- The tiers are described, not re-tested for whether they differ. With small tier groups, their order may not hold.
- A good result does not make the model clinically valid (D28).

## 8. No changes after seeing the results

- Report the result even if it is disappointing.
- Do **not** change the model, features, preprocessing, threshold, tiers, exclusions or measures because of it, and present the same test set as an independent test again.
- Later improvements are allowed as new work, but this test set can then no longer give an independent estimate for them. That would need new data.
- If a **programming error** is found after the results are seen (the code does not do what this plan says), it may be fixed. Report both the old and corrected results and describe the error.
- Any other departure from this plan is recorded in section 10.

## 9. How it will be run (step 14)

1. Branch from `main`, after this plan is committed.
2. Write the evaluation code as a function in a new notebook section.
3. **Dry run on the validation set first** to find programming errors. These validation numbers are not new evidence and change nothing in this plan.
4. Run the full automated tests. They must pass.
5. Point the function at the test set and run it. Save the output with the library versions and the Git commit of this plan.
6. Update the B5 test so that it allows exactly the planned new test-set lines, and add the final values to `TESTS.md` and the tests. Later reruns of the notebook repeat the same fixed calculation; they are checks of reproducibility, not new evaluations.
7. Write the interpretation following section 7, including the disclosure in section 2. Update the README, checklist, FEATURES and DECISIONS.
8. The author reviews before commit, merge and push.

## 10. Deviations

None so far.
