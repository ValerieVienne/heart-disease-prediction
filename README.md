# 📊 Heart Disease Risk Model: an interpretable triage case study

A data science study that predicts coronary artery disease from 13 patient measurements, using logistic regression. It focuses on the questions behind the score: which errors matter, how far the results can be trusted, and where the model fails.

> **Portfolio project** by [Valerie Vienne](https://github.com/ValerieVienne), demonstrating model evaluation, risk thresholds, explainability, subgroup analysis and robustness testing.

## ⚠️ Important disclaimer

**This is a portfolio data science project. It is not a medical device or a clinical tool. Do not use it for diagnosis, treatment or any decision about a person's health.**

- The interpretations are based on this dataset only and were developed with the help of AI (Claude, by Anthropic).
- **No doctor or other medical professional has validated them.** This includes the judgements about what "makes medical sense".
- Before any real-life application or product, qualified medical professionals would have to validate and refine the problem definition, inputs, thresholds, risk tiers and interpretations.
- That alone would not be enough. A real product would also need validation on new patient data and the legal and regulatory approvals that apply to it.

If you are worried about your health, talk to a medical professional.

## 🔗 Live demo

**[Open the public demo](https://heart-disease-prediction-7bwrv8zrvh3fwggqsqekfp.streamlit.app/)**: made-up examples only, **not for medical use**. You cannot enter your own values there ([why](#run-the-app)). If the app has gone to sleep on the free hosting, wake it with the button on the page and wait for it to start.

## Status

| Part | State |
|---|---|
| Analysis on training and validation data | Done, in [the notebook](heart_disease_data_exploration.ipynb) |
| Final test-set evaluation | Done once, following a [plan](FINAL_TEST_PLAN.md) committed beforehand |
| Automated tests | Done: pytest checks of data, split, leakage safeguards and recorded results ([TESTS.md](TESTS.md)). No CI yet |
| Model card | [MODEL_CARD.md](MODEL_CARD.md) |
| App | [Examples-only public demo](https://heart-disease-prediction-7bwrv8zrvh3fwggqsqekfp.streamlit.app/), and a full app for your own computer (see below) |

## App preview

The full app running on one computer ([how to run it](#run-the-app)). It is **not for medical use**. The profile shown is made up.

![The app with a made-up example: a medical disclaimer, the 13 inputs, an estimate of 89.4% in the high tier, and the three tiers on a scale](docs/images/app-result.png)

<details>
<summary><b>What moved the estimate</b></summary>

The chart describes how the model calculated this made-up example. It does not show causes of disease, and several bars have uncertain directions.

![Bar chart of how each input raised or lowered the model score, with notes on how to read it](docs/images/app-explanation.png)

</details>

<details>
<summary><b>Why there is no score when information is missing</b></summary>

From the earlier 183-patient development model.

![Bar chart: recall falls from 84.5% to 58.3% when both ca and thal are filled in automatically](docs/images/app-missing-inputs.png)

</details>

<details>
<summary><b>How the app shows the final test</b></summary>

A small internal test on 56 patients, not external or clinical validation. The test set was not completely unseen.

![Final test: 28 of 28 patients with disease flagged and 11 of 28 false alarms, with a warning and 95% intervals](docs/images/app-final-test.png)

</details>

## Final test result

The final model (logistic regression fitted on the 243 training and validation patients) was tested at threshold 0.30. **56 of the 60 test patients were scored** (28 with and 28 without disease). The other 4 got no score because `ca` or `thal` was missing.

| Measure | Test result | 95% interval | Cross-validation before the test |
|---|---|---|---|
| Recall | 100% (28 of 28) | 87.9% to 100% | 86.5% |
| Specificity | 60.7% (17 of 28) | 42.4% to 76.4% | 72.0% |
| ROC-AUC | 0.944 | 0.871 to 0.994 | 0.876 (mean of folds), 0.885 (pooled) |

| Tier | Patients | With disease |
|---|---|---|
| Low (up to 0.10) | 9 | 0 |
| Medium (0.10 to 0.30) | 8 | 0 |
| High (above 0.30) | 39 | 28 (71.8%) |

**How to read it:**

- **This does not mean the model misses nobody.** It missed none of these 28 sick patients; the interval goes down to 87.9%, and cross-validation missed 15 of 111.
- Recall was **higher than in cross-validation**, which lies below the test interval. The test cannot say why.
- Specificity, AUC and the tier shares are compatible with cross-validation. That does not show they are equal or good enough.
- **11 of 28 healthy patients were flagged** (39%).
- With 9 and 8 patients, empty low and medium tiers do not show zero risk.
- There was no pass or fail line.

**Important context:** this is a small internal test, not external or clinical validation. The test set was not completely unseen, because the initial exploration used all 303 patients and showed the diagnosis of those with missing values. The plan was [amended before any test scoring](FINAL_TEST_PLAN.md#10-deviations-and-amendments). Nothing was changed because of the result.

**All other results below come from development** (training and validation data), mostly from the 183-patient development model. They are not test results.

## The question

- **Target:** `disease = num > 0`, meaning significant artery narrowing on angiography. It is not every heart problem.
- **Intended use (hypothetical):** decision support for clinic triage, not self-diagnosis. Some inputs need clinical tests.
- **Costs of errors:** a missed case is worse than a false alarm, so recall is the headline metric, always shown with specificity.

## Data

[UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), Cleveland subset: 303 patients, 45.9% with disease. The patients were referred to cardiology clinics, so the results cannot be assumed to apply to the general population.

The data is split into 183 training, 60 validation and 60 test patients (stratified, seed 42). Six patients have a missing `ca` or `thal` value. In the model pipeline, such gaps are filled with the most frequent value learned from the data used for fitting.

Citation: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. [doi:10.24432/C52P4X](https://doi.org/10.24432/C52P4X). Licensed under CC BY 4.0.

## How it works

```
UCI data (303 patients)
      │
      ▼
stratified split ──► test set (60): used once, for the final evaluation
      │
      ├──► validation set (60): baselines and robustness checks
      ▼
training set (183)
      │   pipeline: impute ► scale ► logistic regression
      ▼
5-fold cross-validation ──► model comparison
      ▼
out-of-fold probabilities ──► threshold, risk tiers, error and subgroup analysis
```

## Main results

### Model choice

Five models had a cross-validated ROC-AUC between 0.858 and 0.886, with standard deviations of 0.026 to 0.036. The differences are small compared with the variation between folds, so the simplest and most explainable model, logistic regression, was kept.

### Threshold: the original target was revised

The initial goal was **95% recall**. On out-of-fold predictions, reaching it needs a threshold between 0.10 and 0.05, which flags 77% to 86% of all patients. The filter would then barely filter, so the target was revised. The project reports the trade-off and uses risk tiers.

At threshold 0.30, recall is **84.5%** (71 of 84 sick patients) and specificity is **70.7%**.

| Tier | Predicted probability | Patients | Share with disease |
|---|---|---|---|
| Low | up to 0.10 | 42 | 11.9% |
| Medium | 0.10 to 0.30 | 41 | 19.5% |
| High | above 0.30 | 100 | 71.0% |

- **"Low risk" does not mean "healthy":** about 1 patient in 8 in the low tier had the disease.
- The low and medium tiers are not statistically distinguishable at this sample size.
- The model underestimated risk in the low tier: 4.3% predicted against 11.9% observed.

### What the model relies on

Mostly the number of coloured vessels (`ca`), sex, the ST slope during exercise, the stress-test result (`thal`) and chest pain type.

- Patients without chest pain symptoms get the highest chest pain contribution. This probably reflects how patients were referred.
- Small weights, including unexpected negative ones for age and fasting blood sugar, were too uncertain to interpret.
- Category codes are treated as evenly spaced numbers, which does not match the observed disease shares. One-hot encoding improved AUC only slightly (about 0.01), so the simple encoding is kept for now.
- These explanations describe the model, not the causes of disease.

### Performance by sex and age

Out-of-fold, threshold 0.30:

| Group | Patients / sick | Recall | Specificity |
|---|---|---|---|
| Women | 63 / 16 | 68.8% | 80.9% |
| Men | 120 / 68 | 88.2% | 61.5% |
| Under 50 | 51 / 15 | 80.0% | 77.8% |
| 50 to 59 | 75 / 36 | 83.3% | 69.2% |
| 60 and over | 57 / 33 | 87.9% | 62.5% |

- **Sex:** the recall gap is not statistically significant (Fisher p = 0.12), but with only 16 sick women this does not show equal performance. The specificity difference is borderline (p = 0.047). The model should not be assumed to work equally well for both sexes.
- **Per-sex features:** no reliable difference in model weights was found, and one could not be ruled out.
- **Age:** no difference between the three groups is established, which does not show that they perform equally.

### Robustness: missing test results

When `ca` and `thal` were removed for every patient and filled in automatically, recall at 0.30 fell from **84.5% to 58.3%**: 35 of 84 sick patients were missed instead of 13. The filled values (no coloured vessels, normal stress test) look reassuring, and the pipeline gives no warning.

## 🛑 Design decision: no score without `ca` and `thal`

**If `ca` or `thal` is missing, the app shows no risk score** and says which result is missing. This is option A, chosen for now.

| | Option A: show no score (**chosen**) | Option B: use a reduced model (not for now) |
|---|---|---|
| Behaviour | Names the missing result and gives no estimate | Switches to a model trained without `ca` and `thal` |
| Benefit | One model to check and explain | Patients without these results still get a score |
| Drawback | No help until both results are available | At 0.30: recall 79.8%, specificity 61.6% (full model with all inputs: 84.5% and 70.7%) |
| Extra work | A missing-input check and a clear message | Its own threshold, risk tiers, calibration, error and subgroup analysis, and final test |

**Why A:** the intended use already assumes that clinical test results are available, and a second model would have to be validated on the same small dataset.

**When to revisit:** if the tool should help decide *who gets these tests*, it must work without them. That is a different use case, which would need a new problem definition, only inputs available at that stage, and its own validation. The current test set has been used, so an independent final test of a new model would need new data.

The app implements this rule and extends it: **it shows no score if any of the 13 inputs is missing** (D35). The notebook pipeline on its own would still fill missing values, so the app checks the inputs before calling the model.

**Rule for the final test (fixed before any test-set scoring):** only test patients with both `ca` and `thal` are scored, and the number who get no score is reported. The final results will therefore describe only patients with both values. Training and cross-validation results include filled-in gaps.

The model, measures and rules for reading the result are set out in [FINAL_TEST_PLAN.md](FINAL_TEST_PLAN.md). The threshold rule kept 0.30 if cross-validated recall on the 243 patients was at least 80% (a project choice, not a medical target); it was 86.5% (96 of 111), with specificity 72.0% (95 of 132).

## Limitations

- **The test set was not completely unseen:** the initial data exploration used all 303 patients and showed the diagnosis of the patients with missing `ca` or `thal`.
- **Small dataset:** 303 patients from the Cleveland subset, with few women. Many subgroup results have wide uncertainty.
- **Referred patients:** disease rates and some patterns reflect who was sent for testing.
- **Old data:** the dataset dates from 1989.
- **No external validation.** The final test is small and internal, and the test set is now used: later changes need new data for an independent estimate.
- **No clinical review** of the interpretations or decisions.
- **Repeated exploration:** many comparisons were made, so isolated findings could be due to chance.

## Run it locally

Python 3.12. The data is downloaded when the notebook runs, so it needs network access.

```powershell
git clone https://github.com/ValerieVienne/heart-disease-prediction.git
cd heart-disease-prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab heart_disease_data_exploration.ipynb
```

Run the cells from top to bottom. Running from the project folder overwrites the three `shap_*.png` images. `requirements.txt` sets minimum versions, so newer libraries may give slightly different numbers.

## Run the app

There are two versions. Both are **portfolio demonstrations, not for medical use**.

| | Full app (your computer) | [Public demo](https://heart-disease-prediction-7bwrv8zrvh3fwggqsqekfp.streamlit.app/) |
|---|---|---|
| Entry file | `app.py` | `demo/streamlit_app.py` |
| Inputs | Type your own made-up values, or load an example | **Made-up examples only.** Inputs can be switched off to see the no-score rule |
| Model | Fitted when the app starts, on the 243 training and validation patients | Saved averages and weights; **loads no patient records** |

**Why can't visitors of the public demo enter their own values?** It is hosted on Streamlit Community Cloud, whose [terms of use](https://streamlit.io/terms-of-use) do not allow shared apps to process health information. So the demo has no fields for health data. This is a precaution, not a legal assessment.

**To try other combinations, run the full app on your own computer** (after the setup in [Run it locally](#run-it-locally)):

```powershell
streamlit run app.py --server.address localhost
```

The `--server.address localhost` part matters: it makes the app reachable only from your computer. **Without it, the app shows the examples only.** The full app does not save what you enter, and Streamlit's usage statistics are switched off. Please use made-up values.

Both versions have four parts: try the model or an example (with a chart of what moved each estimate), how it works, how good it is, and limits and fairness. No score is shown unless all 13 inputs are valid. Neither version scores the test patients.

To run the demo version on your computer:

```powershell
streamlit run demo/streamlit_app.py
```

## Run the tests

```powershell
python -m pytest
```

The tests run the notebook's code offline on a cached copy of the dataset (about 2 minutes). They check that results stay the same, not that the model is correct or clinically valid.

## Project files

| File | Content |
|---|---|
| [heart_disease_data_exploration.ipynb](heart_disease_data_exploration.ipynb) | The analysis: code, results, graphs and interpretations |
| [heart_disease_data_exploration.py](heart_disease_data_exploration.py) | The original script, kept for reference. It does not include the later checks |
| [ML Project Checklist](ML%20Project%20Checklist%20learned%20on%20the%20heart%20disease%20project.md) | Reusable checklist with detailed findings |
| [FEATURES.md](FEATURES.md) | Project steps and their state |
| [DECISIONS.md](DECISIONS.md) | Why things are the way they are |
| [MODEL_CARD.md](MODEL_CARD.md) | Intended use, performance and limitations of the model |
| [TESTS.md](TESTS.md) | Values that must not change silently |
| [tests/](tests/) | Pytest checks and the cached dataset (CC BY 4.0) |
| [docs/images/](docs/images/) | App screenshots used in this README |
| [app.py](app.py) | The full app, for your own computer |
| [demo/](demo/) | The examples-only public demo, its saved model settings and package versions |
| [app_ui.py](app_ui.py) | The screens both versions share |
| [heart_rules.py](heart_rules.py) | Input and decision rules and the model's arithmetic |
| [heart_model.py](heart_model.py) | Fits the final model for the full app |
| [export_demo_model.py](export_demo_model.py) | Saves the model settings for the public demo |
| [app_charts.py](app_charts.py), [app_results.py](app_results.py) | The app's charts and the recorded results it shows |

## What real-world use would require

1. Validation and refinement by medical professionals of the use case, inputs, thresholds, tiers and wording.
2. Validation on new, larger and more recent patient data from the intended setting, with enough women and other relevant groups.
3. A review of whether every input is available at the time of the decision.
4. Implementation and testing of the missing-input rules, plus monitoring after deployment.
5. Legal, privacy and medical-device regulatory review.

## Tech stack

| Tool | Role |
|---|---|
| Python, pandas, NumPy | Data handling |
| scikit-learn | Pipelines, models, cross-validation, metrics |
| XGBoost | Model comparison |
| SHAP | Explainability |
| SciPy | Confidence intervals and Fisher's exact test |
| Matplotlib, Jupyter | Graphs and notebook |
| ucimlrepo | Dataset download |
| Streamlit, Altair | App and interactive charts |

## Credits

This project was developed with the help of AI: [Claude](https://claude.ai) (Anthropic), through Claude Code. It helped convert the script into a notebook, add statistical and robustness checks, draft interpretations and write documentation. AI help is not medical or expert validation.
