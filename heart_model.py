"""The final model and the app's decision rules, with no user interface.

The notebook is the main version of the analysis (DECISIONS.md D20). This module refits the same
final model for the app; `tests/test_app.py` checks that it matches the notebook's model.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / "tests" / "data" / "heart_disease.csv"   # CC BY 4.0, see its README

THRESHOLD = 0.30   # flag at this probability or higher (FINAL_TEST_PLAN.md, D33)
LOW_TIER = 0.10    # low tier up to and including this probability

# One entry per input, in the model's column order.
# Numbers have wide limits that only reject obvious typing errors; they are not medical limits.
INPUTS = {
    "age": {"label": "Age (years)", "number": (18, 100, 1),
            "help": "Age in years."},
    "sex": {"label": "Sex", "choices": {0: "Female", 1: "Male"},
            "help": "Recorded as female or male in the dataset."},
    "cp": {"label": "Chest pain type", "choices": {1: "Typical angina", 2: "Atypical angina",
                                                   3: "Non-anginal pain", 4: "No symptoms (asymptomatic)"},
           "help": "How the chest pain was classified."},
    "trestbps": {"label": "Resting blood pressure (mm Hg)", "number": (60, 260, 1),
                 "help": "Measured on admission to hospital."},
    "chol": {"label": "Serum cholesterol (mg/dl)", "number": (80, 700, 1),
             "help": "In mg/dl, not mmol/l."},
    "fbs": {"label": "Fasting blood sugar above 120 mg/dl", "choices": {0: "No", 1: "Yes"},
            "help": "Whether fasting blood sugar was above 120 mg/dl."},
    "restecg": {"label": "Resting ECG result",
                "choices": {0: "Normal", 1: "ST-T wave abnormality",
                            2: "Probable or definite left ventricular hypertrophy"},
                "help": "Electrocardiogram at rest."},
    "thalach": {"label": "Maximum heart rate achieved", "number": (50, 230, 1),
                "help": "Highest heart rate reached in the exercise test."},
    "exang": {"label": "Angina during exercise", "choices": {0: "No", 1: "Yes"},
              "help": "Whether exercise brought on angina."},
    "oldpeak": {"label": "ST depression during exercise", "number": (0.0, 10.0, 0.1),
                "help": "ST depression caused by exercise, compared with rest."},
    "slope": {"label": "Slope of the exercise ST segment",
              "choices": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
              "help": "Shape of the ST segment at peak exercise."},
    "ca": {"label": "Major vessels coloured by fluoroscopy", "choices": {0: "0", 1: "1", 2: "2", 3: "3"},
           "help": "Number of major vessels (0 to 3). Needs a clinical imaging test."},
    "thal": {"label": "Thal test result", "choices": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
             "help": "Result recorded as 'thal' in the dataset."},
}
FEATURES = list(INPUTS)

# Made-up profiles to show how the app works. They are not real patients.
EXAMPLES = {
    "Made-up example 1": {"age": 58, "sex": 1, "cp": 4, "trestbps": 134, "chol": 246, "fbs": 0, "restecg": 0,
                          "thalach": 142, "exang": 0, "oldpeak": 1.2, "slope": 2, "ca": 1, "thal": 7},
    "Made-up example 2": {"age": 44, "sex": 0, "cp": 3, "trestbps": 118, "chol": 216, "fbs": 0, "restecg": 0,
                          "thalach": 168, "exang": 0, "oldpeak": 0.2, "slope": 1, "ca": 0, "thal": 3},
}


def load_training_data():
    """The 243 training and validation patients. The test patients are dropped here and never used."""
    data = pd.read_csv(DATA)
    features, disease = data.drop(columns="num"), (data["num"] > 0).astype(int).rename("disease")
    features_243, _, disease_243, _ = train_test_split(
        features, disease, test_size=60, stratify=disease, random_state=42)
    return features_243, disease_243


def fit_model(features, disease):
    """The pipeline fixed in FINAL_TEST_PLAN.md, section 3."""
    model = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    return model.fit(features, disease)


def is_blank(value):
    return value is None or (isinstance(value, float) and np.isnan(value))


def missing_inputs(values):
    return [name for name in FEATURES if is_blank(values.get(name))]


def invalid_inputs(values):
    """Entered values that are not an allowed code or are outside the typing limits."""
    invalid = []
    for name, spec in INPUTS.items():
        value = values.get(name)
        if is_blank(value):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            invalid.append(name)
        elif "choices" in spec:
            if value not in spec["choices"]:
                invalid.append(name)
        else:
            low, high, _ = spec["number"]
            if not low <= value <= high:
                invalid.append(name)
    return invalid


def outside_training_range(values, features):
    """Numbers beyond anything among the training patients: the model has no evidence there."""
    outside = {}
    for name, spec in INPUTS.items():
        if "number" in spec and not is_blank(values.get(name)):
            low, high = features[name].min(), features[name].max()
            if not low <= values[name] <= high:
                outside[name] = (low, high)
    return outside


def tier_of(probability):
    """Same boundaries as pd.cut(bins=[0, 0.10, 0.30, 1], include_lowest=True) in the notebook."""
    if probability <= LOW_TIER:
        return "low"
    if probability <= THRESHOLD:
        return "medium"
    return "high"


def contributions(model, row):
    """How far each input moves the model's log-odds from its value for an average training patient.

    For this pipeline: log-odds = intercept + sum of (weight x standardised input).
    """
    standardised = model[:-1].transform(row)[0]
    estimator = model.named_steps["model"]
    return pd.Series(estimator.coef_[0] * standardised, index=FEATURES), float(estimator.intercept_[0])


def assess(model, values):
    """Apply the input rules first, then the model. No score unless all 13 inputs are valid (D26, D35)."""
    missing, invalid = missing_inputs(values), invalid_inputs(values)
    if missing or invalid:
        return {"status": "no_score", "missing": missing, "invalid": invalid}
    row = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
    probability = float(model.predict_proba(row)[0, 1])
    parts, intercept = contributions(model, row)
    return {"status": "scored", "probability": probability, "tier": tier_of(probability),
            "flagged": probability >= THRESHOLD, "contributions": parts, "intercept": intercept}
