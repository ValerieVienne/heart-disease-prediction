"""Fits the final model for the local app, and gives access to the rules in `heart_rules.py`.

The notebook is the main version of the analysis (DECISIONS.md D20). This module refits the same
final model; `tests/test_app.py` checks that it matches the notebook's model.
"""
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from heart_rules import (EXAMPLES, FEATURES, INPUTS, LOW_TIER, THRESHOLD, ModelParameters, assess,  # noqa: F401
                         contributions, invalid_inputs, is_blank, missing_inputs, outside_training_range,
                         parameters_of, tier_of)

DATA = Path(__file__).parent / "tests" / "data" / "heart_disease.csv"   # CC BY 4.0, see its README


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
