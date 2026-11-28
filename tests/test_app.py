"""The app: its input rules, its model, the numbers it shows and a smoke test of the screens."""
import ast
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from pytest import approx
from streamlit.testing.v1 import AppTest

import app_results as results
import heart_model as hm

PROJECT = Path(__file__).resolve().parent.parent
FINAL = "# FINAL TEST (FINAL_TEST_PLAN.md"
CV243 = "# Cross-validation on the 243 training + validation patients"
EXAMPLE = hm.EXAMPLES["Made-up example 1"]


@pytest.fixture(scope="module")
def fitted():
    features, disease = hm.load_training_data()
    return hm.fit_model(features, disease), features, disease


# Input rules (D26, D35)

def test_app_valid_profile_gets_a_score(fitted):
    outcome = hm.assess(fitted[0], EXAMPLE)
    assert outcome["status"] == "scored" and 0 < outcome["probability"] < 1


@pytest.mark.parametrize("name", hm.FEATURES)
@pytest.mark.parametrize("blank", [None, float("nan")])
def test_app_no_score_if_any_input_is_missing(fitted, name, blank):
    outcome = hm.assess(fitted[0], {**EXAMPLE, name: blank})
    assert outcome["status"] == "no_score" and outcome["missing"] == [name]
    assert "probability" not in outcome
    without_key = {k: v for k, v in EXAMPLE.items() if k != name}
    assert hm.assess(fitted[0], without_key)["status"] == "no_score"


@pytest.mark.parametrize("name, value", [("cp", 0), ("cp", 5), ("thal", 4), ("ca", 4), ("sex", 2),
                                         ("age", 5), ("chol", 0), ("oldpeak", -1.0), ("age", "63"),
                                         ("sex", True), ("chol", float("inf"))])
def test_app_no_score_for_invalid_values(fitted, name, value):
    outcome = hm.assess(fitted[0], {**EXAMPLE, name: value})
    assert outcome["status"] == "no_score" and outcome["invalid"] == [name]


def test_app_warns_outside_training_range(fitted):
    _, features, _ = fitted
    assert hm.outside_training_range(EXAMPLE, features) == {}
    assert list(hm.outside_training_range({**EXAMPLE, "age": 90}, features)) == ["age"]


def test_app_every_training_row_is_a_valid_input(fitted):
    complete = fitted[1].dropna()
    for row in complete.to_dict("records"):
        assert not hm.invalid_inputs(row), row


# Decision rules

@pytest.mark.parametrize("probability, tier", [(0.0, "low"), (0.10, "low"), (0.1000001, "medium"),
                                               (0.30, "medium"), (0.3000001, "high"), (1.0, "high")])
def test_app_tier_boundaries(probability, tier):
    assert hm.tier_of(probability) == tier


def test_app_flag_matches_threshold(fitted):
    for values in hm.EXAMPLES.values():
        outcome = hm.assess(fitted[0], values)
        assert outcome["flagged"] == (outcome["probability"] >= 0.30)


def test_app_contributions_add_up_to_the_estimate(fitted):
    outcome = hm.assess(fitted[0], EXAMPLE)
    log_odds = outcome["intercept"] + outcome["contributions"].sum()
    assert 1 / (1 + math.exp(-log_odds)) == approx(outcome["probability"])


def test_app_examples_are_made_up(fitted):
    data = pd.read_csv(hm.DATA)[hm.FEATURES]
    for name, values in hm.EXAMPLES.items():
        assert not (data == pd.Series(values)).all(axis=1).any(), f"{name} matches a dataset patient"


# Same model as the notebook, and no test patients

def test_app_model_is_the_notebooks_final_model(notebook, fitted):
    model, features, disease = fitted
    ns = notebook.ns(FINAL)
    pd.testing.assert_frame_equal(features, ns["X_rest"], check_dtype=False)
    assert disease.tolist() == ns["y_rest"].tolist()
    assert not set(features.index) & set(ns["X_test"].index)
    for step, attribute in [("impute", "statistics_"), ("scale", "mean_"), ("scale", "scale_"),
                            ("model", "coef_"), ("model", "intercept_")]:
        np.testing.assert_allclose(getattr(model.named_steps[step], attribute).astype(float),
                                   getattr(ns["final_model"].named_steps[step], attribute).astype(float))
    assert hm.THRESHOLD == ns["final_threshold"]


def test_app_code_does_not_keep_or_score_test_patients():
    source = (PROJECT / "heart_model.py").read_text(encoding="utf-8")
    assert "features_243, _, disease_243, _ = train_test_split(" in " ".join(source.split())
    for name in ["app.py", "app_ui.py", "app_charts.py", "app_results.py", "heart_rules.py",
                 "demo/streamlit_app.py"]:
        code = (PROJECT / name).read_text(encoding="utf-8")
        assert not re.search(r"read_csv|train_test_split|heart_disease\.csv", code), name
        ast.parse(code)


def test_app_arithmetic_equals_the_pipeline(fitted):
    """The app calculates estimates itself, so that the public demo needs no scikit-learn."""
    model, features, _ = fitted
    complete = features.dropna()
    expected = model.predict_proba(complete)[:, 1]
    got = [hm.assess(model, row)["probability"] for row in complete.to_dict("records")]
    np.testing.assert_allclose(got, expected, rtol=1e-10)


# Public demo (D38)

def saved_parameters():
    saved = json.loads((PROJECT / "demo" / "model_parameters.json").read_text(encoding="utf-8"))
    return saved, hm.ModelParameters(np.array(saved["mean"]), np.array(saved["scale"]),
                                     np.array(saved["coef"]), saved["intercept"])


def test_demo_saved_model_is_the_notebooks_final_model(notebook):
    saved, parameters = saved_parameters()
    final = notebook.ns(FINAL)["final_model"]
    assert set(saved) == {"about", "features", "mean", "scale", "coef", "intercept"}, "settings only, no records"
    assert saved["features"] == hm.FEATURES
    expected = hm.parameters_of(final)
    for name in ["mean", "scale", "coef", "intercept"]:
        np.testing.assert_allclose(getattr(parameters, name), getattr(expected, name), rtol=1e-8)


def test_demo_gives_the_same_estimates_as_the_local_app(fitted):
    _, parameters = saved_parameters()
    for values in hm.EXAMPLES.values():
        assert hm.assess(parameters, values)["probability"] == approx(hm.assess(fitted[0], values)["probability"])


def test_demo_examples_cover_all_tiers_inside_the_training_range(fitted):
    model, features, _ = fitted
    assert [hm.assess(model, v)["tier"] for v in hm.EXAMPLES.values()] == ["high", "low", "medium"]
    for name, values in hm.EXAMPLES.items():
        assert hm.outside_training_range(values, features) == {}, name


def test_demo_modules_need_neither_scikit_learn_nor_the_fitting_code():
    code = ("import sys, heart_rules, app_ui; "
            "bad = [m for m in ('sklearn', 'heart_model', 'xgboost', 'shap') if m in sys.modules]; "
            "sys.exit(', '.join(bad) or 0)")
    result = subprocess.run([sys.executable, "-c", code], cwd=PROJECT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_demo_requirements_are_pinned():
    lines = (PROJECT / "demo" / "requirements.txt").read_text(encoding="utf-8").split()
    packages = [line for line in lines if "==" in line]
    assert sorted(p.split("==")[0] for p in packages) == ["altair", "numpy", "pandas", "streamlit"]


def test_config_does_not_force_a_local_address():
    """A localhost address in the shared config would stop the hosted demo from starting."""
    config = (PROJECT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert not re.search(r"^\s*address\s*=", config, re.MULTILINE)
    assert "gatherUsageStats = false" in config


# Numbers shown in the app match the study

def test_app_final_test_numbers(notebook):
    final = notebook.ns(FINAL)["final_results"]
    assert [results.TEST[k] for k in ["tp", "fn", "tn", "fp"]] == [final[k] for k in ["tp", "fn", "tn", "fp"]]
    assert results.TEST["scored"] == final["n"]
    assert results.TEST["measures"]["ROC-AUC"] == tuple(
        approx(final[k], abs=0.0005) for k in ["auc", "auc_low", "auc_high"])
    for tier, (patients, sick, _, _) in results.TEST["tiers"].items():
        assert final["tiers"][tier] == (patients, sick)
    printed = notebook.out(FINAL)
    for measure in ["Recall", "Specificity"]:
        _, low, high = results.TEST["measures"][measure]
        assert f"(95% interval {low:.1%} to {high:.1%})" in printed
    for _, _, low, high in results.TEST["tiers"].values():
        assert f"(95% interval {low:.1%} to {high:.1%})" in printed


def test_app_cross_validation_numbers(notebook):
    ns = notebook.ns(CV243)
    cv = results.CROSS_VALIDATION
    assert (cv["caught"], cv["cleared"]) == (ns["caught_rest"], ns["cleared_rest"])
    assert (cv["sick"], cv["healthy"]) == (ns["n_sick_rest"], ns["n_healthy_rest"])
    assert cv["measures"]["ROC-AUC"] == approx(ns["fold_aucs"].mean(), abs=0.0005)
    table = ns["rest_table"]
    assert [tuple(v) for v in cv["tiers"].values()] == list(zip(table["patients"], table["sick"]))


def test_app_threshold_table(notebook):
    ns = notebook.ns("proba_cv = cross_val_predict")
    truth = ns["y_train"].to_numpy()
    for threshold, (caught, alarms) in results.THRESHOLDS.items():
        flagged = ns["proba_cv"] >= threshold
        assert (int(flagged[truth == 1].sum()), int(flagged[truth == 0].sum())) == (caught, alarms), threshold


def test_app_group_missing_input_and_weight_numbers(notebook):
    ns = notebook.ns("# How far can the weights")
    table = ns["stability"]
    assert set(results.CLEAR_WEIGHTS) == set(table.index[(table["low"] > 0) | (table["high"] < 0)])
    sex_text = notebook.out("from scipy.stats import binomtest, fisher_exact")
    age_text = notebook.out("# Performance by age group")
    for group, _, _, sick, recall, low, high, specificity in results.GROUPS:
        if group == "Sex":
            assert f"(95% interval {low:.1%} to {high:.1%})" in sex_text
        else:
            assert f"= {recall:.1%} ({low:.0%} to {high:.0%})" in age_text
    by_sex = notebook.out('sex_train = X_train["sex"].values')
    for _, label, patients, sick, recall, _, _, specificity in results.GROUPS[:2]:
        assert (f"{label.lower()} patients: {patients} sick: {sick} recall: {recall} "
                f"specificity: {specificity}") in by_sex
    ages = notebook.ns("# Performance by age group")["age_counts"]
    for (_, _, patients, sick, recall, _, _, specificity), counts in zip(results.GROUPS[2:], ages.values()):
        (caught, missed), (cleared, alarms) = counts["recall"], counts["specificity"]
        assert (caught + missed + cleared + alarms, caught + missed) == (patients, sick)
        assert (caught / sick, cleared / (cleared + alarms)) == (approx(recall, abs=0.0005),
                                                                 approx(specificity, abs=0.0005))
    robust = notebook.out("# What do the robustness results mean")
    for (label, recall, specificity, missed), line in zip(
            results.MISSING_TESTS, ["all inputs", "missing ca", "missing thal", "missing ca and thal"]):
        assert re.search(rf"^{line} AUC \S+ recall {recall:.3f} specificity {specificity:.3f} "
                         rf"missed {missed}/84", robust, re.MULTILINE), label


# Screens

def run_page(name):
    app = AppTest.from_file(str(PROJECT / name), default_timeout=60).run()
    assert not app.exception, app.exception
    return app


@pytest.fixture
def server_address():
    """Set how the app was started, and put the setting back afterwards."""
    previous = st.get_option("server.address")
    yield lambda value: st.config.set_option("server.address", value)
    st.config.set_option("server.address", previous)


@pytest.fixture
def run_app(server_address):
    def start():
        server_address("localhost")
        return run_page("app.py")
    return start


def button(app, label):
    return next(b for b in app.button if b.label == label)


def page_text(app):
    return " ".join(str(element.value) for kind in [app.markdown, app.info, app.warning, app.error, app.caption]
                    for element in kind)


def metric_values(app):
    return {metric.label: metric.value for metric in app.metric}


def typing_widgets(app):
    """Anything a visitor could type or upload their own data into."""
    return [*app.number_input, *app.text_input, *app.text_area, *app.get("file_uploader"), *app.get("chat_input")]


def test_app_starts_blank_with_disclaimer_and_no_score(run_app):
    app = run_app()
    assert "Not for medical use" in " ".join(e.value for e in app.error)
    assert all(box.value is None for box in [*app.selectbox, *app.number_input])
    assert len(app.selectbox) + len(app.number_input) == 13
    assert "No score yet" in page_text(app)
    assert "Model estimate" not in metric_values(app)


def test_app_example_shows_a_score_and_clearing_one_input_removes_it(run_app):
    app = run_app()
    button(app, "Made-up example 1").click().run()
    assert not app.exception, app.exception
    assert "Model estimate" in metric_values(app)
    app.selectbox(key="thal").set_value(None).run()
    assert "Model estimate" not in metric_values(app)
    assert "Missing: Thal result" in page_text(app)
    button(app, "Clear all").click().run()
    assert all(box.value is None for box in [*app.selectbox, *app.number_input])


def test_app_low_tier_example_says_low_risk_is_not_healthy(run_app):
    app = run_app()
    button(app, "Made-up example 2").click().run()
    assert not app.exception, app.exception
    assert metric_values(app)["Risk tier"] == "Low"
    assert "Low risk does not mean healthy" in page_text(app)


@pytest.mark.parametrize("address", [None, "0.0.0.0", "192.168.1.20"])
def test_app_has_no_input_fields_unless_started_for_this_computer_only(server_address, address):
    server_address(address)
    app = run_page("app.py")
    assert not typing_widgets(app)
    assert [box.key for box in app.selectbox] == ["profile"]
    assert "Input fields are switched off" in page_text(app)


def test_demo_offers_no_way_to_enter_health_data_even_on_localhost(server_address):
    server_address("localhost")
    app = run_page("demo/streamlit_app.py")
    assert not typing_widgets(app)
    assert [box.key for box in app.selectbox] == ["profile"]
    assert [box.key for box in app.multiselect] == ["switched_off"]
    assert list(app.selectbox(key="profile").options) == list(hm.EXAMPLES)
    assert not app.button


def test_demo_explains_why_and_how_to_run_locally():
    app = run_page("demo/streamlit_app.py")
    assert "Not for medical use" in " ".join(e.value for e in app.error)
    shown = page_text(app)
    assert "Why can't I enter my own values?" in shown
    assert "do not allow shared apps to process health information" in shown
    assert "not for medical use" in shown
    commands = " ".join(str(block.value) for block in app.code)
    assert "git clone" in commands and "streamlit run app.py --server.address localhost" in commands


def test_demo_loads_no_patient_records(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the public demo must not read a data file")

    monkeypatch.setattr(pd, "read_csv", refuse)
    assert "Model estimate" in metric_values(run_page("demo/streamlit_app.py"))


def test_demo_profiles_and_switching_inputs_off():
    app = run_page("demo/streamlit_app.py")
    for name, tier in zip(hm.EXAMPLES, ["High", "Low", "Medium"]):
        app.selectbox(key="profile").set_value(name).run()
        assert metric_values(app)["Risk tier"] == tier, name
    app.multiselect(key="switched_off").set_value(["ca", "thal"]).run()
    assert not app.exception, app.exception
    assert "Model estimate" not in metric_values(app)
    assert "Missing: Coloured vessels (ca), Thal result" in page_text(app)
    assert [bar.proto.text for bar in app.get("progress")] == ["11 of 13 inputs available"]
    app.multiselect(key="switched_off").set_value([]).run()
    assert "Model estimate" in metric_values(app)
