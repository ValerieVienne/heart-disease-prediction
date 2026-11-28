"""Public demo for hosting: made-up examples only. Not for medical use.

It has no fields for health data and loads no patient records: the model comes from
`model_parameters.json`, written by `export_demo_model.py` (D38).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))    # the shared modules

import numpy as np
import streamlit as st

import app_ui
from heart_rules import FEATURES, ModelParameters

st.set_page_config(page_title="Heart disease risk model: portfolio demo", page_icon="📊", layout="wide")

saved = json.loads((Path(__file__).parent / "model_parameters.json").read_text(encoding="utf-8"))
assert saved["features"] == FEATURES, "the saved model settings do not match the app's inputs"
model = ModelParameters(np.array(saved["mean"]), np.array(saved["scale"]), np.array(saved["coef"]),
                        saved["intercept"])
app_ui.render(model, public=True)
