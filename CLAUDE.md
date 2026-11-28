# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Working rules

- **Before changing anything,** read `FEATURES.md`, `DECISIONS.md` and `TESTS.md`.
- **After a change,** update them and re-check the numbers in `TESTS.md`.
- **Keep `README.md` and `MODEL_CARD.md` current.** They repeat results and decisions. Keep their medical disclaimers prominent (`DECISIONS.md` D28), and label which model each result comes from.
- **Before any work that touches the test set,** read `FINAL_TEST_PLAN.md` and follow it.
- **One branch per task.** Create a branch from `main` before editing, and keep its code and related doc changes together. Do only that task, and list other gaps as later tasks.
- **The user reviews the diff first.** Leave changes uncommitted unless the user asks you to commit.

## Commands

Python 3.12, with the virtual environment in `.venv/`. Commands are for PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Work on the notebook interactively (or open it in VS Code with the .venv kernel)
.\.venv\Scripts\python.exe -m jupyter lab heart_disease_data_exploration.ipynb

# Run the whole notebook from top to bottom and save its outputs
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace heart_disease_data_exploration.ipynb

# Run the full app (without --server.address localhost it shows examples only)
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost

# Preview the public demo, and re-save its model settings if the final model changes
.\.venv\Scripts\python.exe -m streamlit run demo/streamlit_app.py
.\.venv\Scripts\python.exe export_demo_model.py

# Run all tests (offline, about 2 minutes)
.\.venv\Scripts\python.exe -m pytest

# Run one test (it still executes the notebook once if the test needs results)
.\.venv\Scripts\python.exe -m pytest -k test_d8_by_sex
```

- The notebook downloads the UCI Heart Disease dataset (`fetch_ucirepo(id=45)`) on each run, so it needs network access.
- When run from the project root, the notebook overwrites the tracked files `shap_bar.png`, `shap_beeswarm.png` and `shap_missed_patient.png`.
- Outputs are saved in the notebook. After changing code, rerun it from top to bottom so the saved outputs match the code.
- Tests execute the notebook's code cells in order (`tests/conftest.py`) with the cached data in `tests/data/`, and find cells by a text marker that must match exactly one cell. The saved outputs are not tested.
- `test_b5_...` allows only known lines mentioning the test set. Do not add lines to it without the user's explicit decision.
- There is no lint configuration or CI. `requirements.txt` also lists packages that nothing uses yet (joblib, python-dotenv, seaborn).

## Architecture

The analysis is in `heart_disease_data_exploration.ipynb`: code, outputs, graphs and interpretations, with no functions. `heart_disease_data_exploration.py` is the original script, kept as a reference; make changes in the notebook only (`DECISIONS.md` D20). Interpretation cells go with the checklist Markdown file, so update both together. Later sections depend on variables from earlier ones, and names such as `logreg`, `model`, `m`, `pred` and `summary` are reassigned along the way, so check which definition is live before moving or editing a block.

The sections run in this order:

1. **Load and explore.** The target is `disease = num > 0`, where `num` is the original 0–4 label.
2. **Split.** Stratified, `random_state=42`: 60 test, 60 validation, and the rest (183) for training.
3. **Baselines.** An always-healthy dummy, then logistic regression scored on validation, with a threshold sweep.
4. **Model comparison.** Logistic regression, random forest and XGBoost, by 5-fold ROC AUC on the training set using the shared `cv` splitter. The later analysis uses `logreg`.
5. **Thresholds and risk tiers.** Based on out-of-fold training probabilities (`proba_cv`). The tiers are low (≤0.10), medium (0.10–0.30) and high (>0.30).
6. **Error analysis and explanation.** Sick patients rated low risk, performance by sex, coefficients and SHAP.
7. **Robustness.** Permutation importance and missing-input tests on validation, then cross-validated comparisons with features dropped and with one-hot encoding. `logreg_onehot` is only compared with `logreg`; nothing later uses it.
8. **Later additions.** Performance by age, then cross-validation on `X_rest` (training plus validation, 243) for the final model and its threshold rule (`FINAL_TEST_PLAN.md`).

### App

There are two entry points that share the screens in `app_ui.py`: `app.py` (full app for the user's computer) and `demo/streamlit_app.py` (public demo). Input rules, tiers and the model's arithmetic are in `heart_rules.py` (NumPy and pandas only), model fitting in `heart_model.py`, charts in `app_charts.py`, and copied result numbers in `app_results.py`. When the notebook's results or final model change, update these and rerun `export_demo_model.py`; `tests/test_app.py` compares them with the notebook.

- **The public demo is live** at https://heart-disease-prediction-7bwrv8zrvh3fwggqsqekfp.streamlit.app/ (D40). It is deployed from `main`, so treat a push that touches `demo/`, the shared modules or `.streamlit/config.toml` as a change to the live app, and check the site afterwards.
- **The public demo must never offer a way to type or upload data** (the hosting terms bar health information, D38). It must not import `heart_model` or scikit-learn, or read data files. `demo/requirements.txt` pins only what it needs; add any new import of the shared modules there.
- `app.py` shows input fields only on `localhost` (D39). Do not set `server.address` in `.streamlit/config.toml`.
- Keep the disclaimer visible, give no score unless all 13 inputs are valid (D35), and never score or load the test patients in app code (D37).
- Tests of the screens use Streamlit's `AppTest`; they do not check chart layout, so look at the app after changing a chart. The README shows screenshots of the full app from `docs/images/`; they are taken by hand or by a throwaway script, so retake them when the screens or numbers change, keeping warnings visible and using only made-up inputs.

## Conventions to preserve

- **Leakage:** `num` encodes the answer and must stay out of the features (`X` drops both `num` and `disease`). The `X_leak` block adds it back on purpose to show the effect of leakage.
- **Preprocessing:** keep imputation, scaling and encoding inside an sklearn `Pipeline`, so that they are fitted only on training data or the training folds. The earlier standalone `imputer` block is exploratory.
- **Test set:** it has been used for the final evaluation (notebook section 14, `FINAL_TEST_PLAN.md`). Do not use it for any model, feature or threshold choice, and do not present it as an independent test of anything changed later. Notebook and test reruns only reproduce the fixed calculation.
- **Data coding:** `sex` is 0 for women and 1 for men. `cp`, `restecg`, `slope` and `thal` are category codes, so compare their counts or shares, not their averages. The missing values to handle are in `ca` and `thal`.
- **Hardcoded results:** labels and comments contain counts from the current split and model, such as 183 training patients, 84 sick, 99 healthy and 5 sick patients in the low tier. This includes the `/84` and `/99` in f-strings. Update them if the split, model or tier cutoffs change.
