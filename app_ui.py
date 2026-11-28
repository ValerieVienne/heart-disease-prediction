"""The app's screens, shared by the full local app (`app.py`) and the public demo (`demo/`)."""
import numpy as np
import pandas as pd
import streamlit as st

import app_charts as charts
import app_results as results
import heart_rules as hm

REPOSITORY_URL = "https://github.com/ValerieVienne/heart-disease-prediction"
TERMS_URL = "https://streamlit.io/terms-of-use"
LOCAL_STEPS = """git clone https://github.com/ValerieVienne/heart-disease-prediction.git
cd heart-disease-prediction
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py --server.address localhost"""
MODEL_CARD_URL = "https://github.com/ValerieVienne/heart-disease-prediction/blob/main/MODEL_CARD.md"
SHORT_NAMES = {"age": "Age", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure",
               "chol": "Cholesterol", "fbs": "Fasting blood sugar", "restecg": "Resting ECG",
               "thalach": "Maximum heart rate", "exang": "Exercise angina", "oldpeak": "ST depression",
               "slope": "ST slope", "ca": "Coloured vessels (ca)", "thal": "Thal result"}
GROUPS_OF_INPUTS = [
    ("About the patient", ["age", "sex", "cp"]),
    ("At rest", ["trestbps", "chol", "fbs", "restecg"]),
    ("Exercise test", ["thalach", "exang", "oldpeak", "slope"]),
    ("Further tests (required)", ["ca", "thal"]),
]

def show_chart(chart, numbers=None):
    """A chart, with its numbers available as a table."""
    st.altair_chart(chart, width="stretch", theme=None)
    if numbers is not None:
        with st.expander("Show the numbers"):
            st.dataframe(numbers, hide_index=True, width="stretch")


def load_values(values):
    for name, spec in hm.INPUTS.items():
        value = values.get(name)
        if value is not None and "number" in spec:
            value = type(spec["number"][2])(value)
        st.session_state[name] = value


def input_widget(name):
    spec = hm.INPUTS[name]
    if "choices" in spec:
        st.selectbox(spec["label"], list(spec["choices"]), index=None, key=name, help=spec["help"],
                     format_func=spec["choices"].get, placeholder="Select")
    else:
        low, high, step = spec["number"]
        st.number_input(spec["label"], min_value=low, max_value=high, value=None, step=step, key=name,
                        help=spec["help"], placeholder="Enter a number",
                        format="%.1f" if isinstance(step, float) else "%d")


def described(name, value):
    spec = hm.INPUTS[name]
    return spec["choices"][value] if "choices" in spec else f"{value:g}"


def own_inputs():
    """Local app only: fields for the visitor's own made-up values."""
    st.markdown("Fill in **all 13 inputs** or load a made-up example. The result updates as you type. "
                "Please do not enter information that identifies a real person.")
    buttons = st.columns([1] * (len(hm.EXAMPLES) + 1) + [2])
    for column, (label, example) in zip(buttons, hm.EXAMPLES.items()):
        column.button(label, on_click=load_values, args=(example,), width="stretch")
    buttons[len(hm.EXAMPLES)].button("Clear all", on_click=load_values, args=({},), width="stretch")

    for column, (title, names) in zip(st.columns(4), GROUPS_OF_INPUTS):
        with column:
            st.markdown(f"**{title}**")
            for name in names:
                input_widget(name)
    return {name: st.session_state.get(name) for name in hm.FEATURES}


def example_inputs():
    """Public demo: fixed made-up profiles only. There is no way to type in a value."""
    st.info(
        "**Why can't I enter my own values?** This public demo is hosted on Streamlit Community Cloud. Its "
        f"[terms of use]({TERMS_URL}) do not allow shared apps to process health information. So this demo "
        "has no fields for health data: it only shows made-up profiles.", icon="🔒")
    with st.expander("Want to try more combinations? Run the full app on your own computer"):
        st.markdown(
            "The full version has a field for all 13 inputs. It runs on your own computer, is set up to be "
            "reachable only from it, does not save what you enter, and has Streamlit's usage statistics "
            "switched off. **It is still a portfolio demo and not for medical use**, so please try made-up "
            "values. You need Python 3.12 and Git.")
        st.code(LOCAL_STEPS, language="powershell")
        st.markdown(f"[Project and instructions on GitHub]({REPOSITORY_URL})")

    left, right = st.columns(2)
    profile = left.selectbox("Choose a made-up profile", list(hm.EXAMPLES), key="profile",
                             help="These profiles are invented. They are not real patients.")
    switched_off = right.multiselect(
        "Test the missing-value rule: switch inputs off", hm.FEATURES, key="switched_off",
        format_func=SHORT_NAMES.get, placeholder="All inputs are on")
    values = {name: None if name in switched_off else hm.EXAMPLES[profile][name] for name in hm.FEATURES}

    for column, (title, names) in zip(st.columns(4), GROUPS_OF_INPUTS):
        with column:
            st.markdown(f"**{title}**")
            for name in names:
                shown = "*switched off*" if values[name] is None else described(name, values[name])
                st.markdown(f"{SHORT_NAMES[name]}: **{shown}**")
    return values


def render(model, public, training_features=None):
    """Draw the whole page. `public=True` offers made-up examples only."""
    # ------------------------------------------------------------------ header
    st.title("📊 Heart disease risk model")
    st.caption("A data science portfolio project by Valerie Vienne, built with AI assistance")
    st.error(
        "**Not for medical use.** This is a portfolio demonstration, not a medical device. Do not use it for "
        "diagnosis, treatment or any health decision. No medical professional has validated it or its "
        "interpretations. If you are worried about your health, talk to a medical professional.",
        icon="⚠️")

    try_tab, how_tab, quality_tab, limits_tab = st.tabs(
        ["Try an example" if public else "Try the model", "How it works", "How good is it?",
         "Limits and fairness"])

    # ------------------------------------------------------------------ tab 1
    with try_tab:
        values = example_inputs() if public else own_inputs()
        outcome = hm.assess(model, values)
        st.divider()
        st.subheader("Result")

        if outcome["status"] == "no_score":
            entered = len(hm.FEATURES) - len(outcome["missing"])
            st.progress(entered / len(hm.FEATURES),
                        text=f"{entered} of {len(hm.FEATURES)} inputs {'available' if public else 'entered'}")
            if outcome["missing"]:
                missing = ", ".join(SHORT_NAMES[n] for n in outcome["missing"])
                st.info(f"**No score yet.** Missing: {missing}.", icon="ℹ️")
            if outcome["invalid"]:
                st.warning("**No score.** Check these values: "
                           + ", ".join(SHORT_NAMES[n] for n in outcome["invalid"]))
            st.caption("This app never guesses a missing value. When two key test results were "
                       "filled in automatically in the study, far more patients with disease were missed "
                       "(see Limits and fairness).")
        else:
            probability, tier = outcome["probability"], outcome["tier"]
            # the public demo only shows fixed examples, which are inside the training range (tested)
            outside = {} if public else hm.outside_training_range(values, training_features)
            if outside:
                details = "; ".join(f"{SHORT_NAMES[n]} (training range {low:g} to {high:g})"
                                    for n, (low, high) in outside.items())
                st.warning(f"**Unreliable estimate.** Outside anything the model learned from: {details}.", icon="⚠️")

            first, second, third = st.columns(3)
            first.metric("Model estimate", f"{probability:.1%}", border=True,
                         help="The model's predicted probability of significant artery narrowing.")
            second.metric("Risk tier", tier.capitalize(), border=True)
            third.metric("30% cut-off", "Flagged" if outcome["flagged"] else "Not flagged", border=True,
                         help="The study flags estimates of 30% or higher.")
            show_chart(charts.risk_scale(probability, hm.LOW_TIER, hm.THRESHOLD))
            st.caption("Low: up to 10% · Medium: above 10%, up to 30% · High: above 30%")

            patients, sick = results.CROSS_VALIDATION["tiers"][tier]
            st.markdown(f"**For context:** in cross-validation on the 243 study patients, **{sick} of {patients}** "
                        f"patients in the **{tier}** tier had the disease ({sick / patients:.0%}). This describes "
                        "a group in this study, not any individual.")
            if tier == "low":
                st.warning("**Low risk does not mean healthy.** In cross-validation, about 1 in 10 patients in the "
                           "low tier had the disease, more than the model predicted.", icon="⚠️")

            st.markdown("#### What moved this estimate?")
            parts = outcome["contributions"]
            table = pd.DataFrame({
                "name": [SHORT_NAMES[n] for n in parts.index], "value": parts.values,
                "direction": np.where(parts.values >= 0, "Raises the score", "Lowers the score"),
                "detail": [f"value: {described(n, values[n])}" for n in parts.index]})
            table["detail"] += [
                " (clearer direction)" if n in results.CLEAR_WEIGHTS else " (uncertain direction)" for n in parts.index]
            top = table.sort_values("value", key=abs, ascending=False).head(3)
            st.markdown("Largest effects: " + "; ".join(
                f"**{row['name']}** {'raises' if row['value'] >= 0 else 'lowers'} the score"
                + ("" if row["detail"].endswith("(clearer direction)") else " (uncertain)")
                for _, row in top.iterrows()) + ".")
            show_chart(charts.signed_bars(table, "Push on the model score (log-odds)", "Push"),
                       table.rename(columns={"name": "Input", "value": "Push", "direction": "Effect",
                                             "detail": "Value"}))
            average = 1 / (1 + np.exp(-outcome["intercept"]))
            st.markdown(
                f"**How to read this:** the model starts from an average training patient (estimate "
                f"{average:.0%}). Each bar shows how an input moves the score from there; longer bars count more. "
                "The bars add up in the model's internal units, not in percentage points. They describe **the "
                "model**, not causes of disease, and changing a value here does not show what would happen to a "
                "person.")
            st.info("**Not every bar is equally reliable.** In development checks, only "
                    f"**{', '.join(SHORT_NAMES[n] for n in results.CLEAR_WEIGHTS)}** had a clear direction. "
                    "Do not read meaning into the other bars, even long ones, including age and fasting blood "
                    "sugar. Hover over a bar to see which kind it is.", icon="ℹ️")

    # ------------------------------------------------------------------ tab 2
    with how_tab:
        st.subheader("From 13 inputs to a risk tier")
        steps = st.columns(4)
        for column, (title, text) in zip(steps, [
            ("1. Inputs", "13 measurements. In this app, all of them are required."),
            ("2. Same scale", "Each value is rescaled using the average and spread of the training patients."),
            ("3. Weighted sum", "Logistic regression multiplies each value by a learned weight and adds them up."),
            ("4. Estimate and tier", "The sum becomes a probability. Low: up to 10%. Medium: 10% to 30%. "
                                     "High: above 30%. Estimates of 30% or higher are flagged."),
        ]):
            with column.container(border=True):
                st.markdown(f"**{title}**")
                st.write(text)

        st.markdown("**What does it predict?** Significant narrowing of a heart artery (over 50% of the diameter), "
                    "as seen on angiography. It does **not** predict heart attacks or every heart problem.")
        st.markdown(f"**What did it learn from?** {results.CROSS_VALIDATION['patients']} patients from the "
                    "[UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (Cleveland, "
                    "1989; Janosi, Steinbrunn, Pfisterer and Detrano; CC BY 4.0), referred to cardiology clinics.")
        st.markdown("**Why logistic regression?** In five-model comparisons, more complex models were not clearly "
                    "better, so the simplest and easiest to explain was kept.")

        st.subheader("The model's weights")
        weights = pd.Series(hm.parameters_of(model).coef, index=hm.FEATURES)
        table = pd.DataFrame({
            "name": [SHORT_NAMES[n] for n in weights.index], "value": weights.values,
            "direction": np.where(weights.values >= 0, "Raises the score", "Lowers the score"),
            "detail": ["clear direction in development checks" if n in results.CLEAR_WEIGHTS
                       else "uncertain: do not interpret on its own" for n in weights.index]})
        show_chart(charts.signed_bars(table, "Weight per standard deviation (higher value of the input)", "Weight"),
                   table.rename(columns={"name": "Input", "value": "Weight", "direction": "Effect",
                                         "detail": "Reliability"}))
        st.markdown(
            "- A longer bar means the model reacts more to that input. The unit is one *standard deviation*, "
            "so for yes/no inputs such as sex it is not the difference between the two groups.\n"
            f"- Development checks (on the earlier 183-patient model) found a clear direction only for "
            f"**{', '.join(SHORT_NAMES[n] for n in results.CLEAR_WEIGHTS)}**.\n"
            "- **Chest pain:** having no symptoms raises the score most. This looks backwards and probably "
            "reflects who was referred for testing.\n"
            "- **A known weakness:** category codes (chest pain type, ECG, ST slope, thal) are treated as evenly "
            "spaced numbers, which does not match what was observed.\n"
            "- Weights describe the model, **not what causes disease**. No clinician has reviewed them.")

        with st.expander("What each input means"):
            st.dataframe(pd.DataFrame(
                [{"Input": spec["label"], "Meaning": spec["help"],
                  "Options": ", ".join(spec["choices"].values()) if "choices" in spec else "number"}
                 for spec in hm.INPUTS.values()]), hide_index=True, width="stretch")

    # ------------------------------------------------------------------ tab 3
    with quality_tab:
        test, cv = results.TEST, results.CROSS_VALIDATION
        st.subheader("Final test on patients held back from training")
        st.markdown(f"**{test['scored']} of {test['patients']}** test patients were scored; {test['no_score']} "
                    "got no score because a required test result was missing. The plan was written before "
                    "scoring.")
        tiles = st.columns(3)
        tiles[0].metric("Recall: patients with disease flagged", f"{test['tp']} of {test['tp'] + test['fn']}", border=True)
        tiles[1].metric("Specificity: without disease not flagged", f"{test['tn']} of {test['tn'] + test['fp']}",
                        border=True)
        tiles[2].metric("False alarms", f"{test['fp']} of {test['tn'] + test['fp']}", border=True)
        st.warning("**Catching all 28 does not mean the model misses nobody.** The sample is small, and in "
                   "cross-validation 15 of 111 patients with disease were missed.", icon="⚠️")

        st.markdown("#### How certain are these numbers?")
        st.markdown("🔵 Test result with its 95% interval (the line)  \n🟧 Value from cross-validation before the test")
        table = pd.DataFrame([{"name": name, "value": v, "low": low, "high": high, "reference": cv["measures"][name]}
                              for name, (v, low, high) in test["measures"].items()])
        renamed = {"name": "Measure", "value": "Test", "low": "95% from", "high": "95% to",
                   "reference": "Cross-validation"}
        shares = table[table["name"] != "ROC-AUC"]
        show_chart(charts.intervals(shares, shares["name"].tolist(), x_title="Share of patients"),
                   shares.rename(columns=renamed))
        ranking = table[table["name"] == "ROC-AUC"]
        show_chart(charts.intervals(ranking, ["ROC-AUC"], x_title="ROC-AUC (a score from 0 to 1, not a percentage)",
                                    percent=False), ranking.rename(columns=renamed))
        st.markdown(
            "- A **wide line** means much uncertainty.\n"
            "- **Recall** was higher on the test than in cross-validation, which lies outside the test interval. "
            "The test cannot tell why.\n"
            "- The other cross-validation values fall inside the intervals. That does not show equal performance.\n"
            "- **ROC-AUC** measures ranking: 0.5 is a coin flip, 1.0 is perfect ordering.")

        st.markdown("#### Who was flagged?")
        st.dataframe(pd.DataFrame(
            {"Flagged": [test["tp"], test["fp"]], "Not flagged": [test["fn"], test["tn"]]},
            index=["Had the disease", "Did not have the disease"]), width="stretch")

        st.markdown("#### Share with disease in each tier")
        st.markdown("🔵 Test, with 95% interval  \n🟧 Cross-validation")
        rows = []
        for tier, (patients, sick, low, high) in test["tiers"].items():
            cv_patients, cv_sick = cv["tiers"][tier]
            rows.append({"name": tier.capitalize(), "value": sick / patients, "low": low, "high": high,
                         "reference": cv_sick / cv_patients, "test_count": f"{sick} of {patients}",
                         "cv_count": f"{cv_sick} of {cv_patients}"})
        table = pd.DataFrame(rows)
        show_chart(charts.intervals(table, ["Low", "Medium", "High"], x_title="Share with disease"),
                   table[["name", "test_count", "cv_count"]].rename(
                       columns={"name": "Tier", "test_count": "Test", "cv_count": "Cross-validation"}))
        st.caption("No test patient in the low or medium tier had the disease, but with 9 and 8 patients this "
                   "does not show zero risk.")

        st.subheader("The trade-off behind the 30% cut-off")
        st.caption("Earlier 183-patient development model, cross-validation. Moving this slider only explores "
                   "the study; it does not change the app's cut-off.")
        chosen = st.select_slider("Explore a threshold", options=list(results.THRESHOLDS), value=0.30,
                                  format_func=lambda t: f"{t:.2f}")
        caught, alarms = results.THRESHOLDS[chosen]
        left, right = st.columns(2)
        left.metric("Patients with disease missed", f"{84 - caught} of 84", border=True)
        right.metric("False alarms", f"{alarms} of 99", border=True)
        table = pd.DataFrame([row for t, (c, a) in results.THRESHOLDS.items() for row in
                              [{"threshold": t, "measure": "Recall", "value": c / 84},
                               {"threshold": t, "measure": "Specificity", "value": (99 - a) / 99}]])
        show_chart(charts.threshold_lines(table, chosen),
                   pd.DataFrame([{"Threshold": t, "Sick caught (of 84)": c, "False alarms (of 99)": a}
                                 for t, (c, a) in results.THRESHOLDS.items()]))
        st.markdown("A lower threshold catches more patients with disease but raises more false alarms. The first "
                    "goal, catching at least 95%, would have flagged 77% to 86% of everyone, so it was revised.")

    # ------------------------------------------------------------------ tab 4
    with limits_tab:
        st.subheader("Why the app refuses to guess missing test results")
        st.caption("Earlier 183-patient development model. Each input was removed for every patient and filled "
                   "with its most common value.")
        table = pd.DataFrame([{"name": label, "value": recall,
                               "detail": f"{missed} of 84 with disease missed; specificity {specificity:.1%}"}
                              for label, recall, specificity, missed in results.MISSING_TESTS])
        show_chart(charts.share_bars(table, [r[0] for r in results.MISSING_TESTS]),
                   pd.DataFrame(results.MISSING_TESTS,
                                columns=["Situation", "Recall", "Specificity", "Sick missed (of 84)"]))
        st.markdown("The filled-in values, **no coloured vessels** and a **normal thal result**, look reassuring. "
                    "With both filled in, patients with disease missed rose from 13 to 35. The app therefore shows "
                    "**no score if any of the 13 inputs is missing**. Filling other inputs was not checked well "
                    "enough to rely on it: filling in chest pain type or sex, for example, pushed estimates up and "
                    "added false alarms.")

        st.subheader("Does it work equally well for everyone?")
        st.caption("Earlier 183-patient development model, cross-validation at 30%. The final test is too small "
                   "to report groups. Dots show recall; lines show 95% intervals.")
        table = pd.DataFrame([{"name": f"{group} ({sick} with disease)", "value": recall, "low": low, "high": high}
                              for _, group, _, sick, recall, low, high, _ in results.GROUPS])
        show_chart(charts.intervals(table, table["name"].tolist(), with_reference=False, x_title="Recall"),
                   pd.DataFrame([{"Group": g, "Patients": n, "With disease": s, "Recall": f"{r:.1%}",
                                  "Specificity": f"{sp:.1%}"} for _, g, n, s, r, _, _, sp in results.GROUPS]))
        st.markdown(
            "- **Women:** recall was lower than for men (69% against 88%). With only 16 women with disease, this "
            "gap is not statistically significant, **which does not show equal performance**. The model should "
            "not be assumed to work equally well for women and men.\n"
            "- **Age:** no difference was established, which does not show equal performance.\n"
            "- Other groups, such as ethnicity, could not be studied with these inputs.")

        st.subheader("Other important limits")
        st.markdown(
            "- A small, old dataset (1989) from one subset, with few women.\n"
            "- Patients were referred for testing: results may not apply to other people.\n"
            "- The test set was **not completely unseen**: early data exploration included all patients.\n"
            "- No external or clinical validation, and no medical review.\n"
            "- Before any real use, medical professionals would need to validate and refine the work, followed "
            "by validation on new data and the required legal and regulatory approvals.")
        st.link_button("Read the full model card", MODEL_CARD_URL)
