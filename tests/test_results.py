"""TESTS.md sections D and E: results that must not change silently.

Expected values are written to the precision shown in TESTS.md.
"""
import re

import numpy as np
from pytest import approx

NUMBER = r"[-+]?\d+(?:\.\d+)?"


def three(value):
    """Matches a value that was recorded with three decimals."""
    return approx(value, abs=0.0005 + 1e-9)


def two(value):
    return approx(value, abs=0.005 + 1e-9)


def numbers(text, label):
    """The numbers that follow `label` on the first printed line that starts with it."""
    for line in text.splitlines():
        if line.startswith(label):
            return [float(n) for n in re.findall(NUMBER, line[len(label):])]
    raise AssertionError(f"no printed line starts with {label!r}")


# D. Results

def test_d1_dummy(notebook):
    ns = notebook.ns('# the "always healthy" predictions')
    assert ns["accuracy_dummy"] == three(0.550)
    assert (ns["recall_dummy"], ns["specificity_dummy"]) == (0.0, 1.0)


def test_d2_logistic_regression_validation(notebook):
    ns = notebook.ns("y_val_predict=logreg.predict(X_val)")
    assert [ns[k] for k in ["accuracy_reg", "recall_reg", "specificity_reg", "roc_auc_reg"]] == [
        three(0.817), three(0.778), three(0.848), three(0.917)]
    assert ns["confusion_matrix_reg"].tolist() == [[28, 5], [6, 21]]


def test_d3_model_comparison(notebook):
    text = notebook.out("models = {")
    expected = {"logreg": (0.886, 0.036), "random forest (cautious)": (0.880, 0.026),
                "random forest": (0.875, 0.027), "xgboost (cautious)": (0.869, 0.036),
                "xgboost (default)": (0.858, 0.030)}
    for name, (mean, std) in expected.items():
        assert numbers(text, name + " mean:") == [three(mean), three(std)], name


def test_d4_d5_out_of_fold_thresholds(notebook):
    ns = notebook.ns("proba_cv = cross_val_predict")
    proba, truth = ns["proba_cv"], ns["y_train"].to_numpy()
    for threshold, recall, specificity, caught, flagged in [(0.30, 0.845, 0.707, 71, 100),
                                                           (0.50, 0.750, 0.859, 63, 77)]:
        predicted = proba >= threshold
        assert (int(predicted[truth == 1].sum()), int(predicted.sum())) == (caught, flagged)
        assert predicted[truth == 1].mean() == three(recall)
        assert (~predicted[truth == 0]).mean() == three(specificity)


def test_d6_d7_risk_tiers(notebook):
    ns = notebook.ns("# 1. Sort each patient into a tier")
    assert ns["table"]["patients"].tolist() == [42, 41, 100]
    assert ns["table"]["sick"].tolist() == [5, 8, 71]
    assert ns["table2"]["mean_predicted"].tolist() == [three(0.043), three(0.175), three(0.741)]
    assert ns["table2"]["share_sick"].tolist() == [three(0.119), three(0.195), three(0.710)]


def test_d8_by_sex(notebook):
    text = notebook.out('sex_train = X_train["sex"].values')
    assert numbers(text, "women patients:") == [63, 16, three(0.688), three(0.809)]
    assert numbers(text, "men patients:") == [120, 68, three(0.882), three(0.615)]


def test_d9_sex_gap_uncertainty(notebook):
    text = notebook.out("from scipy.stats import binomtest, fisher_exact")
    assert "women: recall 11/16 = 68.8% (95% interval 44.4% to 85.8%)" in text
    assert "men: recall 60/68 = 88.2% (95% interval 78.5% to 93.9%)" in text
    assert numbers(text, "recall women")[-1] == three(0.116)
    assert numbers(text, "specificity women")[-1] == three(0.047)


def test_d10_weight_stability(notebook):
    table = notebook.ns("# How far can the weights")["stability"]
    excluding_zero = set(table.index[(table["low"] > 0) | (table["high"] < 0)])
    assert excluding_zero == {"ca", "sex", "slope", "thal", "cp"}
    expected = {"ca": (1.27, 0.73, 2.02), "sex": (0.83, 0.37, 1.52), "slope": (0.60, 0.06, 1.23),
                "thal": (0.54, 0.15, 1.15), "cp": (0.51, 0.11, 1.13)}
    for name, values in expected.items():
        assert table.loc[name, ["weight", "low", "high"]].tolist() == [two(v) for v in values], name
    assert table.loc["chol", "low"] == two(0.0)


def test_d11_odds_ratios_and_missed_patient(notebook):
    text = notebook.out("# How far can the weights")
    assert "sex: odds ratio per 1 unit 5.8" in text
    assert "ca: odds ratio per 1 unit 4.5" in text
    assert "patient 44: final model 0.077, out-of-fold 0.035" in text


def test_d12_per_sex_differences(notebook):
    ns = notebook.ns("# Do the differences between women and men hold up?")
    low, high = np.percentile(ns["weight_diffs"], [2.5, 97.5], axis=0)
    assert len(low) == 12 and ((low <= 0) & (high >= 0)).all()
    low, high = np.percentile(ns["gap_diffs"], [2.5, 97.5], axis=0)
    excluding_zero = [name for name, lo, hi in zip(ns["num_cols_sex"], low, high) if lo > 0 or hi < 0]
    assert excluding_zero == ["trestbps"]
    i = ns["num_cols_sex"].index("trestbps")
    difference = ns["sick_gap"](ns["rows_w"])[i] - ns["sick_gap"](ns["rows_m"])[i]
    assert [difference, low[i], high[i]] == [two(16.36), two(3.74), two(28.58)]


def test_d13_sick_patient_counts(notebook):
    text = notebook.out("# Do the differences between women and men hold up?")
    assert "sick patients with cp = 4: women 13 of 16, men 46 of 68" in text
    assert "sick patients with thal = 3: women 7 of 16, men 15 of 68" in text
    assert "sick patients with exang = 1: women 6 of 16, men 36 of 68" in text


def report_line(text, section, label):
    """AUC, recall, specificity and missed count from one line of part A or B."""
    part = text.split(f"\n{section}. ")[-1] if f"\n{section}. " in text else text
    match = re.search(rf"^{re.escape(label)} AUC ({NUMBER}) recall ({NUMBER}) specificity ({NUMBER}) "
                      r"missed (\d+)/84", part, re.MULTILINE)
    assert match, label
    return [float(g) for g in match.groups()]


def test_d14_missing_at_prediction_time(notebook):
    text = notebook.out("# What do the robustness results mean")
    expected = {"all inputs": (0.845, 13), "missing ca": (0.738, 22), "missing thal": (0.786, 18),
                "missing ca and thal": (0.583, 35), "missing cp": (0.905, 8), "missing sex": (0.881, 10)}
    for label, (recall, missed) in expected.items():
        line = report_line(text, "A", label)
        assert (line[1], line[3]) == (three(recall), missed), label


def test_d15_retrained_models(notebook):
    text = notebook.out("# What do the robustness results mean")
    expected = {"all 13 features": (0.868, 0.845, 0.707), "without ca and thal": (0.819, 0.798, 0.616),
                "without ca, thal and the stress test": (0.797, 0.893, 0.475)}
    for label, values in expected.items():
        assert report_line(text, "B", label)[:3] == [three(v) for v in values], label


def test_d16_repeated_folds(notebook):
    text = notebook.out("# What do the robustness results mean")
    assert numbers(text, "one-hot encoding mean") == [three(0.009), three(0.017), 73, 3, 24]
    assert numbers(text, "without ca and thal mean") == [three(-0.048), three(0.039), 12, 1, 87]


def test_d17_validation_intervals(notebook):
    text = notebook.out("# What do the robustness results mean")
    expected = {"cp": (-0.064, -0.001), "thal": (-0.062, 0.001), "ca": (-0.074, 0.043), "chol": (-0.006, 0.038)}
    for column, interval in expected.items():
        line = next(l for l in text.splitlines() if l.startswith(f"without {column} ") and "(" in l and " to " in l)
        assert [float(n) for n in re.findall(NUMBER, line.split("(")[1])] == [three(v) for v in interval], column


def test_d18_by_age(notebook):
    ns = notebook.ns("# Performance by age group")
    text = notebook.out("# Performance by age group")
    expected = {"under 50": ([12, 3], [28, 8], 0.861), "50 to 59": ([30, 6], [27, 12], 0.863),
                "60 and over": ([29, 4], [15, 9], 0.859)}
    aucs = [float(v) for v in re.findall(rf"^AUC ({NUMBER}) \(", text, re.MULTILINE)]
    assert aucs == [three(values[2]) for values in expected.values()]
    for band, (recall, specificity, _) in expected.items():
        assert ns["age_counts"][band] == {"recall": recall, "specificity": specificity}, band
    p_values = [float(v) for v in re.findall(rf"p = ({NUMBER})", text)]
    assert len(p_values) == 6 and min(p_values) == three(0.248)


def test_d19_final_model_cross_validation(notebook):
    marker = "# Cross-validation on the 243 training + validation patients"
    ns, text = notebook.ns(marker), notebook.out(marker)
    assert (len(ns["y_rest"]), int(ns["y_rest"].sum())) == (243, 111)
    assert not set(ns["X_rest"].index) & set(ns["X_test"].index), "no test patients"
    assert [line.split(":")[0] for line in text.splitlines() if line.startswith("tried ")] == ["tried 0.30"]
    assert (ns["final_threshold"], ns["minimum_met"]) == (0.30, True)
    assert (ns["caught_rest"], ns["cleared_rest"]) == (96, 95)
    assert (ns["fold_aucs"].mean(), ns["fold_aucs"].std()) == (three(0.876), three(0.039))
    assert "pooled out-of-fold 0.885" in text
    assert ns["rest_table"]["patients"].tolist() == [61, 49, 133]
    assert ns["rest_table"]["sick"].tolist() == [6, 9, 96]


def test_d20_evaluation_code_dry_run(notebook):
    text = notebook.out("# Evaluation code for the final test")
    assert "DRY RUN PASSED: recall 26 of 27 and ROC-AUC 0.917 reproduced" in text
    assert "patients: 60 scored: 59 no score: 1" in text


def test_d21_final_test_reproduces(notebook):
    """A reproducibility check of the fixed final calculation, not a new evaluation."""
    marker_text = "# FINAL TEST (FINAL_TEST_PLAN.md"
    ns, text = notebook.ns(marker_text), notebook.out(marker_text)
    assert len(ns["final_model"].named_steps["model"].coef_[0]) == 13
    assert ns["final_model"].named_steps["scale"].n_samples_seen_ == 243
    assert "test patients: 60 scored: 56 no score (missing ca or thal): 4" in text
    result = ns["final_results"]
    assert [result[k] for k in ["n", "tp", "fn", "tn", "fp"]] == [56, 28, 0, 17, 11]
    assert [result[k] for k in ["auc", "auc_low", "auc_high"]] == [three(0.944), three(0.871), three(0.994)]
    assert result["tiers"] == {"low": (9, 0), "medium": (8, 0), "high": (39, 28)}
    assert "recall: 28/28 = 100.0% (95% interval 87.9% to 100.0%)" in text
    assert "specificity: 17/28 = 60.7% (95% interval 42.4% to 76.4%)" in text


# E. Robustness and per-sex results

def test_e1_permutation_importance(notebook):
    importance = notebook.ns("# D1. Shuffle one column")["perm"]
    expected = {"ca": .097, "cp": .035, "thal": .034, "sex": .031, "exang": .011, "thalach": .008,
                "slope": .008, "fbs": .006, "trestbps": .004, "restecg": .004, "age": .004,
                "oldpeak": -.000, "chol": -.011}
    assert importance.to_dict() == {name: three(value) for name, value in expected.items()}


def test_e2_one_input_missing_on_validation(notebook):
    text = notebook.out("# D2. What if one input is missing?")
    assert numbers(text, "validation AUC with all inputs:") == [three(0.917)]
    expected = {"cp": -.029, "thal": -.026, "ca": -.016, "exang": -.013, "sex": -.012, "thalach": -.010,
                "restecg": -.004, "age": -.003, "fbs": -.003, "trestbps": -.002, "oldpeak": .002,
                "slope": .004, "chol": .013}
    for column, change in expected.items():
        assert numbers(text, f"without {column} AUC change:") == [three(change)], column


def test_e3_dropped_features(notebook):
    text = notebook.out("# D3. What if the clinical tests")
    for label, values in {"all 13 features AUC": (0.886, 0.036), "without ca and thal AUC": (0.820, 0.030),
                          "without ca, thal and the stress test (thalach, exang, oldpeak, slope) AUC": (0.796, 0.041)}.items():
        assert numbers(text, label) == [three(v) for v in values], label


def test_e4_one_hot(notebook):
    ns = notebook.ns("logreg_onehot = Pipeline")
    plain, one_hot = ns["s_plain"], ns["s_onehot"]
    assert (plain.mean(), plain.std()) == (three(0.886), three(0.036))
    assert (one_hot.mean(), one_hot.std()) == (three(0.896), three(0.034))
    assert (one_hot - plain).tolist() == [three(v) for v in [0.021, 0.012, 0.006, -0.016, 0.028]]


def test_e5_auc_per_sex(notebook):
    text = notebook.out("# C3. Does the model rank patients")
    assert "women: AUC 0.848 (95% interval 0.719 to 0.948) patients 63 sick 16" in text
    assert "men: AUC 0.848 (95% interval 0.775 to 0.915) patients 120 sick 68" in text


def test_e6_one_model_per_sex(notebook):
    text = notebook.out("# C4. One model per group")
    assert "women: own-model CV AUC 0.839 +/- 0.047" in text
    assert "men: own-model CV AUC 0.837 +/- 0.087" in text
