# FINAL_TEST_PLAN.md: heart disease project

The plan for the final test-set evaluation (FEATURES step 14), written **before any model is scored on the test set**.

**Status: amendment 1 approved by the author on 2026-11-28, before any test-set scoring and before any cross-validation on the 243 patients.** The plan is frozen: later departures go in section 10. The Git history is the record of what came first (original plan: commit `1c6d398`).

## 1. Question

How well does the chosen model, with the threshold and risk tiers set by the rule in section 3, perform on patients that were not used to fit it or to choose them?

This is an internal test on the same dataset. It is not external or clinical validation.

## 2. What is already known about the test patients

The test set has not been used to score any model, but **it is not completely unseen**:

- The initial data exploration used all 303 patients, including those later assigned to the test set: group averages, box plots, disease shares by sex and chest pain type, and value counts.
- That exploration printed the six patients with a missing `ca` or `thal`, **with their diagnosis**. This includes the test patients among them.
- The split cells show the test set's size (60), disease share (46.7%) and number of missing values (4), and impute its gaps without scoring a model.

Also known when amendment 1 was written:

- Results of the 183-patient model on the 60 validation patients, including ROC-AUC 0.917 and recall 96.3% (26 of 27) at threshold 0.30.
- Cross-validation results on the 183 training patients, including recall 84.5%, 86.9% and 88.1% at thresholds 0.30, 0.25 and 0.20.

So the rule in section 3 was **not** chosen without any knowledge of the 243 patients. These facts must be reported with the final results.

## 3. Frozen model and decision rules

| Item | Fixed value |
|---|---|
| Model | Pipeline: most-frequent imputer, standard scaler, `LogisticRegression(max_iter=1000)` with library defaults otherwise |
| Features | All 13; `num` and `disease` excluded |
| Final training data | **`X_rest`, `y_rest`: the 183 training and 60 validation patients together (243: 111 sick, 132 healthy)** (D32). Gaps are filled by the pipeline |
| Threshold | Set by the rule below (D33) |
| Flag | Probability at or above the chosen threshold `t` |
| Risk tiers | `pd.cut(p, bins=[0, 0.10, t, 1], include_lowest=True)`: low up to 0.10, medium above 0.10 up to `t`, high above `t` |
| Boundary | A probability of exactly `t` counts as flagged and as medium tier, as in the existing code |

**Why 243:** the dataset is small, and refitting on training and validation data together after development is common practice. It gives about 33% more training data. It does not guarantee better performance.

### Threshold rule

1. Get out-of-fold probabilities for the 243 patients with `cross_val_predict`, the pipeline above and `StratifiedKFold(5, shuffle=True, random_state=42)`.
2. Recall is the number of sick patients flagged divided by all 111, pooled over the folds.
3. Start at **0.30**. Keep it if recall is **at least 80%**, which means at least **89 of 111**.
4. Otherwise try **0.25**, then **0.20**, and use the first that reaches 80%.
5. If neither does, **use 0.20 and report that the minimum was not met.** No other threshold is tried.
6. The lower tier cut-off stays at 0.10. The upper cut-off equals the chosen threshold.

Only this recall decides the threshold. Other cross-validation results are reported but change nothing in the model, threshold or tiers. The 80% minimum is a project choice and is **not medically validated**. It does not guarantee 80% recall on the test set or in real use.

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
| Recall at the chosen threshold, with counts | 95% Wilson interval |
| Specificity at the chosen threshold, with counts | 95% Wilson interval |
| ROC-AUC | 95% percentile bootstrap interval: 2000 resamples of the scored patients, seed 42; resamples with only one class are redrawn |

**Supporting results**

- Number scored, number sick and healthy among them, and number with no score.
- Confusion matrix and share of patients flagged.
- Per tier: patients, sick patients, share sick with a 95% Wilson interval, and mean predicted probability.
- Overall mean predicted probability next to the share sick.
- For context, an always-healthy rule on the same patients (accuracy, recall, specificity), and the model's accuracy.

**Not reported:** results by sex or age (the groups are too small), other thresholds, other models, or a reduced model.

## 6. Reference values from development

After this amendment is committed, and **before any test-set scoring**, run cross-validation on the 243 patients, apply the threshold rule and record here: the chosen threshold, recall with counts, specificity, ROC-AUC (mean of folds and pooled) and the share sick in each tier. Commit these before the final test. They are then the reference values.

**243-patient values** (run on 2026-11-28, after amendment commit `1f15115` and before any test-set scoring; notebook section 13):

| Measure | Reference value |
|---|---|
| **Chosen threshold** | **0.30**: the 80% minimum was met at the first step, so no other threshold was tried |
| Recall at 0.30 | 86.5% (96 of 111) |
| Specificity at 0.30 | 72.0% (95 of 132) |
| ROC-AUC | 0.876 (mean of 5 folds, std 0.039); 0.885 (pooled out-of-fold predictions) |
| Share sick: low, medium, high tier | 9.8% (6 of 61), 18.4% (9 of 49), 72.2% (96 of 133) |
| Mean predicted: low, medium, high tier | about 5%, 18%, 75% |

**Final decision rules:** flag at 0.30 or higher; tiers cut at 0.10 and 0.30.

The comparison is only approximate: cross-validation models are fitted on parts of the 243, not on all of them. Because the same predictions choose the threshold, their recall at the chosen threshold may be optimistic.

For history, the values from the 183 training patients (not the reference for the final model):

| Measure | 183-patient value |
|---|---|
| Recall at 0.30 | 84.5% (71 of 84) |
| Specificity at 0.30 | 70.7% |
| ROC-AUC | 0.886 (mean of 5 folds); 0.868 (pooled out-of-fold predictions) |
| Share sick: low, medium, high tier | 11.9%, 19.5%, 71.0% |

The explanation, subgroup, calibration, error analysis and robustness results elsewhere in the project describe the **183-patient development model**. They are not rerun for the final model, and the final report must say so.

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

## 9. How it will be run

**First, the 243-patient cross-validation** (its own branch, after this amendment is committed): add it to the notebook, apply the threshold rule, fill in section 6, update the tests and docs. The author reviews, then it is committed. The test set is not used.

**Then the final test (step 14):**

1. Branch from `main`, after the section 6 values are committed.
2. Write the evaluation code as a function in a new notebook section. It takes the fitted model, the data to score and the threshold.
3. **Dry run first to find programming errors:** fit on the 183 training patients and score the 60 validation patients at 0.30. It should reproduce the known results (ROC-AUC 0.917, recall 26 of 27). The final 243-patient model is not dry-run on validation data, because it is trained on those patients. The dry run changes nothing in this plan.
4. Run the full automated tests. They must pass.
5. Fit the final model on the 243 patients, then run the function on the test set. Save the output with the library versions and the Git commits of this plan.
6. Update the B5 test so that it allows exactly the planned new test-set lines, and add the final values to `TESTS.md` and the tests. Later reruns of the notebook repeat the same fixed calculation; they are checks of reproducibility, not new evaluations.
7. Write the interpretation following section 7, including the disclosures in section 2. Update the README, checklist, FEATURES and DECISIONS.
8. The author reviews before commit, merge and push.

## 10. Deviations and amendments

**Amendment 1 (2026-11-28), approved by the author.** Made before any test-set scoring and before any cross-validation on the 243 patients.

| | Original plan (`1c6d398`) | Amended plan |
|---|---|---|
| Final training data | 183 training patients | 243 training and validation patients |
| Threshold | Fixed at 0.30 | Starts at 0.30; may move to 0.25 or 0.20 by the rule in section 3 |
| Tiers | Cut-offs 0.10 and 0.30 | Cut-offs 0.10 and the chosen threshold |
| Reference values | 183-patient cross-validation | 243-patient cross-validation, recorded before scoring |
| Dry run | On validation | Reproduce the known 183-patient validation results |

**Execution (2026-11-28, 21:52):** the dry run passed, all 34 tests then present passed, and the final test was run following sections 3 to 5. **No deviations.** The results are in notebook section 14 and `TESTS.md` D21.

**Reason for amendment 1:** the author asked how validation data is usually used. Refitting on training and validation data together is a common alternative that had not been explained clearly when the original plan was approved. Knowledge at the time is listed in section 2.
