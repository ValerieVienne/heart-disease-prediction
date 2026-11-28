# FEATURES.md: heart disease project

Living list of what the project contains and what state each part is in.
Update the status whenever a step changes. Details and reasoning: `ML Project Checklist learned on the heart disease project.md`. Choices: `DECISIONS.md`. Checks: `TESTS.md`.

Status: `done` = code and interpretation written · `code only` = in the notebook, interpretation not yet written · `planned` = not started

| # | Step | Status | Done when… | Checklist section |
|---|------|--------|-----------|-------------------|
| 1 | Frame the problem | done | Target, user, population, cost of errors, headline metric written down | 1 |
| 2 | Load and explore data | done | UCI data (id=45) loads, 303 rows, target `disease = num > 0`, findings written | 2 |
| 3 | Split the data | done | Stratified 183 train / 60 validation / 60 test, seed 42 | 3 |
| 4 | Missing values | done | `ca` (4) and `thal` (2) imputed with most frequent value, inside the pipeline | 3 |
| 5 | Baselines | done | Always-healthy dummy and logistic regression scored on validation | 5 |
| 6 | Model comparison | done | 5 models compared by 5-fold CV ROC-AUC, simplest kept | 6 |
| 7 | Thresholds and risk tiers | done | Out-of-fold threshold table, tiers low / medium / high | 6, 7 |
| 8 | Calibration | done | Predicted vs observed share sick per tier | 7 |
| 9 | Error analysis | done | The 5 sick patients in the low tier compared with reference groups | 7 |
| 10 | Performance by sex | done (first pass) | Recall and specificity per group at threshold 0.30, with intervals | 7 |
| 11 | Explainability (weights, SHAP) | done | Weights, odds ratios and 3 SHAP plots saved; stability checks; "do the top features make medical sense?" answered (no clinician review) | 8 |
| 12 | Per-sex feature analysis | done | Group averages, per-group AUC with bootstrap, one model per sex, intervals for the differences; interpretation written (hypothesis stays open) | 7 |
| 13 | Robustness | done | Permutation importance, missing-input test (with recall at 0.30), dropped features, one-hot logreg; interpretation written | 9 |
| 14 | Final test-set evaluation | done | Test set scored once, at the very end, with the chosen model and tiers, following `FINAL_TEST_PLAN.md`; interpretation written; no deviations | 3 |
| 15 | Notebook version | done | Script restructured into cells, every number identical to the script run | n/a |
| 16 | Tests | done | `TESTS.md` checks turned into runnable pytest checks (offline; CI not set up) | n/a |
| 17 | App, model card, README | done | Streamlit app (local only, not published), model card, README with limitations | 9 |
| 18 | Performance by age group | done | Recall, specificity and AUC with intervals for 3 age groups at threshold 0.30; interpretation written | 7 |
| 19 | Final-model cross-validation and threshold rule | done | Cross-validation on 243 patients, rule D33 applied (0.30 kept), reference values recorded before test scoring | 6, 7 |
| 20 | README app screenshots | done | Screenshots of the app in the README, with a made-up example and warnings kept visible | n/a |
| 21 | Public examples-only demo | planned | Built and tested; still to be published by the author on Streamlit Community Cloud and checked online | n/a |

## Ideas not yet decided
- Compare recall by sex again with more data or a sex-aware model.
- One-hot encoding of `cp`, `restecg`, `slope`, `thal`: small gain, plain model kept (D24); not revisited before the final test. A later change would need new data for an independent test.
- Missing `ca` or `thal` in the app: no score, decided for now (D26). A reduced model could be revisited later.
- Age-band fairness check: done as step 18.

## Rules for changing this file
- Add a row for every new step. Do not delete rows; mark them `dropped` with a reason in `DECISIONS.md`.
- A step is `done` only when the interpretation is written, not only the code.
