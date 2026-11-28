"""The full app, for your own computer: a portfolio demonstration. Not for medical use.

Run from the project folder:  streamlit run app.py --server.address localhost

The input fields appear only when the app is set to be reachable from this computer alone. Started
any other way, including on a hosting service by mistake, it shows made-up examples only (D39).
Entered values are kept only in the running session; the app does not save them.
"""
import streamlit as st

import app_ui
import heart_model as hm

LOCAL_ADDRESSES = {"localhost", "127.0.0.1"}

st.set_page_config(page_title="Heart disease risk model: portfolio demo", page_icon="📊", layout="wide")


@st.cache_resource
def trained_model():
    features, disease = hm.load_training_data()
    return hm.fit_model(features, disease), features


model, training_features = trained_model()
local = st.get_option("server.address") in LOCAL_ADDRESSES
if not local:
    st.warning("**Input fields are switched off** because the app was not started for this computer only. "
               "To use your own made-up values, run: `streamlit run app.py --server.address localhost`")
app_ui.render(model, public=not local, training_features=training_features)
