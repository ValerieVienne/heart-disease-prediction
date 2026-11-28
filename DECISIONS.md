# DECISIONS.md: heart disease project

Why things are the way they are. Read this before changing preprocessing, metrics, split, seeds or thresholds.
Add new decisions at the bottom with the next number. Never silently overwrite: if a decision changes, mark the old one `superseded by D#`.

Format: **D# · title** · status · decision · reason · evidence (checklist section).

## Problem and target

**D1 · Target is coronary artery disease, 2 classes** · active
`disease = num > 0` (0 = no disease, 1 = angiography showed significant narrowing).
Reason: the original `num` has 5 levels (0 to 4); the use case is a yes/no triage decision. (Checklist 1)

**D2 · Use case is clinic triage decision support, not self-diagnosis** · active
Reason: `ca` and `thal` need clinical tests; the population is patients referred to cardiology clinics, so the model cannot be assumed to work for random people. (Checklist 1)

**D3 · Headline metric is recall, always reported with specificity** · active
Reason: a missed case (delayed treatment) is worse than a false alarm (a checkup). Accuracy treats both equally. Model comparison uses ROC-AUC (threshold-free). (Checklist 1, 4)

## Data

**D4 · `num` is never a feature** · active
`X` drops both `num` and `disease`. The `X_leak` block adds it back on purpose to show leakage (about 100% score). (Checklist 3)

**D5 · Missing values: impute with most frequent value, inside the pipeline** · active
`ca` missing for 4 patients, `thal` for 2 (about 2%). Most frequent, not mean, because they are category-like codes. No "was missing" flag: the missingness looks like chance. Imputer is fitted on training data only. (Checklist 3)

**D6 · Code columns are compared by counts, never by averages** · active
`cp`, `restecg`, `slope`, `thal` are category codes. `sex`: 0 = women, 1 = men. (CLAUDE.md)

## Split and reproducibility

**D7 · Split 183 train / 60 validation / 60 test, stratified, `random_state=42`** · active
Reason: 303 rows is small; a third (about 100) would make test scores swing by several points. (Checklist 3)

**D8 · The test set stays unused until the final evaluation** · active
`X_test`, `y_test` are only split off, summarised and imputed. No model, feature or threshold choice may use them. (Checklist 3)

**D9 · Seed 42 everywhere, one shared `StratifiedKFold(5, shuffle=True, random_state=42)`** · active
Reason: identical folds make models comparable and results repeatable. (Checklist 6)

**D10 · Preprocessing lives inside a `Pipeline`** · active
Reason: cross-validation then re-learns imputing and scaling inside every fold, so nothing leaks. (Checklist 5)

## Modelling

**D11 · Keep logistic regression** · active
Five models compared, CV ROC-AUC: logreg 0.886, forest (cautious) 0.880, forest 0.875, XGBoost (cautious) 0.869, XGBoost 0.858. Spread 0.028, less than one standard deviation, so a tie; the simpler, more explainable model wins. (Checklist 6)

**D12 · Use cautious settings for flexible models** · active
Forest and XGBoost: shallow trees, `min_samples_leaf` 3, learning rate 0.05. No large hyperparameter search with 183 training rows. (Checklist 6)

## Threshold and risk tiers

**D13 · Threshold chosen on out-of-fold training predictions, not on validation** · active
Reason: 84 sick patients give a steadier estimate than 27. On validation, 0.30 looked like 96.3% recall; out-of-fold it is 84.5%. (Checklist 5, 6)

**D14 · Original 95% recall target revised; report the trade-off and use risk tiers** · active, supersedes the single-threshold plan
Reaching 95% recall needs threshold 0.10 to 0.05, which flags 77 to 86% of all patients. Tiers: low below 0.10, medium 0.10 to 0.30, high above 0.30. The README must state that the target was revised and why. (Checklist 6)

**D15 · Low and medium tiers are not statistically distinguishable** · active
Low 5 of 42 sick (11.9%), medium 8 of 41 (19.5%). The supported split is high (71%) versus below 0.30 (about 16%). Keep three tiers for communication but do not over-interpret the 0.10 line. (Checklist 7)

**D16 · No recalibration step** · active
Reason: with 183 patients it adds its own noise. Quote observed frequencies per tier instead of raw probabilities for low-risk patients. The low tier is underestimated (predicted 4.3%, observed 11.9%). (Checklist 7)

## Fairness

**D17 · No separate threshold per sex (for now)** · open
Women: recall 68.8% (11 of 16 sick), men: 88.2% (60 of 68), at threshold 0.30. Gap not significant (p about 0.12). 16 sick women are too few to set a group threshold reliably. Revisit with more data. (Checklist 7; calculated in notebook section 8, TESTS D9)

**D22 · Keep one shared model; no model per sex (for now)** · open
No weight difference between women and men is established (all 12 intervals include zero), and the separate models show no clear AUC gain. This does not show that there is no difference: there are only 16 sick women. Individual weights of the women's model are not interpreted. Revisit with more data. (Checklist 7, TESTS D12)

**D25 · No age-specific threshold (for now)** · open
At threshold 0.30, recall is 80.0%, 83.3% and 87.9% and specificity 77.8%, 69.2% and 62.5% for under 50, 50 to 59 and 60 and over. No difference is established, which does not show equal performance. Report results by age with intervals and revisit with more data. (Checklist 7, TESTS D18)

## Wording rules

**D18 · Report associations as tendencies, "suggests" for n = 5, never "shows"** · active
**D19 · "Low risk" never means "healthy"** · active
Even in the lowest tier about 1 patient in 8 was sick.

## Project structure

**D20 · The notebook is the main version of the analysis** · active
`heart_disease_data_exploration.ipynb` holds code, outputs, graphs and interpretations. Code was copied unchanged from the script, which stays as an untouched reference.
Reason: notebooks are common in data science and keep results next to their interpretation. (FEATURES step 15, TESTS G)

## Explainability

**D21 · Explanations describe the model, not causes; uncertain signs are not interpreted** · active
If a weight's 95% bootstrap interval includes zero, its sign is not given a medical meaning (this covers the negative weights of `age` and `fbs`). Odds ratios are quoted per real unit or clearly marked as per standard deviation. (Checklist 8)

## Robustness

**D23 · The full model must not silently fill a missing `ca` or `thal` at prediction time** · superseded by D26
Filling both gaps lowers out-of-fold recall at 0.30 from 84.5% to 58.3% (35 of 84 sick missed). The tool should warn and either show no score or use a separately trained reduced model, which first needs its own threshold and tier checks. D5 still describes the few gaps in the training data. (Checklist 9, TESTS D14)

**D24 · Keep the plain encoding; no one-hot encoding (for now)** · active
Over 100 repeated folds, one-hot changes AUC by +0.009 (standard deviation 0.017; better in 73, worse in 24). The gain is small, so the existing simple model stays. It may be revisited before the test set is used. It was not revisited: the final test has been run, so this test set cannot give an independent estimate for a changed encoding. (Checklist 9, TESTS D16)

## Missing inputs and project framing

**D26 · No score when `ca` or `thal` is missing (option A)** · active (for now), supersedes D23
The planned app shows no risk score and names the missing result. It never fills these two silently at prediction time. A reduced model (option B) is not used: it needs its own threshold, tiers, calibration, error and subgroup checks and final test on the same small data. Revisit if the tool should help decide who gets these tests; that changes the use case (D1 to D3, especially D2). D5 still applies to gaps in the training data. Implemented in the app (D35), which also covers the other inputs. (Checklist 9, TESTS D14)

**D27 · Final test: how to treat patients with a missing `ca` or `thal`** · active (confirmed by the author 2026-11-28, before any test-set scoring)
In line with D26: score only test patients with both results, and report how many get no score. The final results then describe only patients with both results. Document that training and cross-validation results include filled-in gaps.

**D28 · This is a portfolio project, not a clinical tool** · active
The README states that interpretations are based on this data, were developed with AI help, and need validation and refinement by medical professionals before any real-life application or product. Keep this disclaimer in the README, the future app and the model card.

## Testing

**D29 · Tests run the notebook cells; no copy of the analysis code** · active
`tests/` executes the real code cells in order, offline, with a cached copy of the dataset (`tests/data/`, CC BY 4.0). This replaces the earlier plan to move loading and splitting into functions.
Reason: the notebook is the main version (D20), and a second copy of the code could drift. Cost: every test run executes the whole notebook (about 2 minutes), and tests find cells by text, so renaming code can require updating a test. (TESTS H)

## Final evaluation

**D30 · The final model is fitted on the 183 training patients only** · superseded by D32
Not refitted with the 60 validation patients. The threshold, tiers and checks were developed with the 183; adding data would change the model without a separate check of them. Cost: less training data. (`FINAL_TEST_PLAN.md` section 3)

**D31 · The final evaluation follows a plan written before scoring** · active (approved by the author 2026-11-28)
`FINAL_TEST_PLAN.md` fixes the model, threshold, tiers, who is scored, measures, intervals and how results are read. No model or threshold change in response to the result. The test set is not completely unseen, because the initial exploration used all 303 patients; this is disclosed with the results.

**D32 · The final model is fitted on the 243 training and validation patients** · active (approved by the author 2026-11-28), supersedes D30
Common practice after development, and about 33% more training data on a small dataset; better performance is not guaranteed. The test set is not included. Earlier explanation, subgroup and robustness results describe the 183-patient model. (`FINAL_TEST_PLAN.md` sections 3 and 10)

**D33 · Threshold rule for the final model: minimum cross-validated recall 80%** · active (approved by the author 2026-11-28)
On 243-patient out-of-fold predictions, keep 0.30 if at least 89 of 111 sick patients are flagged; otherwise use the first of 0.25 and 0.20 that reaches this; if neither does, use 0.20 and report that the minimum was not met. Tier cut-offs are 0.10 and the chosen threshold. 80% is a project choice, not medically validated. It was set knowing the validation and 183-patient results, but before any 243-patient cross-validation. D13 still describes how the development threshold was examined. **Result:** recall 96 of 111 (86.5%) at 0.30, so 0.30 is kept. (`FINAL_TEST_PLAN.md` sections 3 and 6, TESTS D19)

**D34 · The final test result is reported as it is; no change follows from it** · active
Run once on 2026-11-28 following the plan, without deviations: 56 of 60 scored; recall 28 of 28 (95% 87.9% to 100%), specificity 17 of 28 (42.4% to 76.4%), ROC-AUC 0.944 (0.871 to 0.994). Development recall (86.5%) is below the test interval; the other development values are inside their intervals. D8 is fulfilled: the test set has now been used, and later changes need new data for an independent estimate. (`FINAL_TEST_PLAN.md`, notebook section 14, TESTS D21)

## App

**D35 · The app shows no score if any of the 13 inputs is missing or invalid** · active (chosen by the author 2026-11-28, option A)
Extends D26 to all inputs. One clear rule, and nothing is filled in silently. Filling other inputs was not checked well enough to rely on it.

**D36 · Number limits and training-range warning** · active (approved by the author after reviewing the app, 2026-11-28)
Number fields reject values outside wide typing limits (not medical limits). A number outside the range seen among the 243 training patients still gets an estimate, with a warning that it is unreliable.

**D37 · The app refits the final model and shows recorded results** · active
`heart_model.py` repeats the split, drops the test patients and fits the same pipeline on 243 patients; a test checks that it equals the notebook's final model. Result numbers are copied into `app_results.py` and tested against the notebook, so opening the app never scores the test set. This is a second copy of a few lines of model code, kept in step by that test (compare D29). The full app saves no model file; the public demo uses saved settings (D38).

**D38 · The public demo shows made-up examples only** · active (option A, chosen by the author 2026-11-28)
Streamlit Community Cloud's terms (last updated November 2025, read 2026-11-28) say a shared app cannot process health information. The demo (`demo/streamlit_app.py`) therefore has no fields to type or upload data: visitors pick one of three made-up profiles and can switch inputs off. It explains why and recommends running the full app locally. It loads saved averages and weights (`demo/model_parameters.json`), no patient records, and needs only the four packages pinned in `demo/requirements.txt`. This lowers the risk but is not a legal assessment: the terms are broadly worded, the model was trained on health records, and the public repository contains the dataset copy. The terms also limit apps that process personal information to personal, non-commercial use. Recheck the terms before publishing.

**D39 · The full app shows input fields only when started for this computer** · active
`app.py` offers input fields only if `server.address` is `localhost` or `127.0.0.1`; otherwise it shows the examples-only screens. This guards against hosting it with input fields by mistake. The address is no longer set in `.streamlit/config.toml`, because that would stop a hosted demo from starting. So the local command is `streamlit run app.py --server.address localhost`. The guard cannot detect other ways of exposing a local app, such as a tunnel or proxy.

**D40 · The examples-only demo is published** · active (published by the author, 2026-11-28)
https://heart-disease-prediction-7bwrv8zrvh3fwggqsqekfp.streamlit.app/
Deployed from `main`, file `demo/streamlit_app.py`. Checked signed out in headless Chrome on the same day: disclaimer and explanation visible, no typing or upload fields apart from the search in the two fixed choice lists (a typed value is not accepted), all three profiles, the no-score rule and all four tabs work. In that automated check, the profile list did not open on the first click after loading; the next click worked. Pushes to `main` that touch the demo or the shared modules can change the live app, so check it after such a push. The cautions in D38 still apply.

## Open questions
