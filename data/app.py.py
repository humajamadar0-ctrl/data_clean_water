"""
Lake Water Quality Checker  -  a small web app for the project.

How to run (in a terminal, in the folder that has this file AND water_quality_model.joblib):
    pip install streamlit scikit-learn joblib
    streamlit run app.py
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path 
st.set_page_config(page_title="Lake Water Quality Checker", page_icon="💧")
st.title("💧 Lake Water Quality Checker")
st.write(
    "Enter a few measurements and the model predicts whether the water is **POOR for aquatic life** "
    "(Dissolved Oxygen below 4 mg/L). Trained on CPCB lake and pond data from Andhra Pradesh, 2018-2020."
)


@st.cache_resource
def load_model():
        model_path = Path(__file__).resolve().parent / "water_quality_model.joblib"
        return joblib.load(model_path)
modle = load_model()

bundle = load_model()
model = bundle["model"]

col1, col2 = st.columns(2)
with col1:
    ph = st.number_input("pH", min_value=4.0, max_value=10.0, value=7.5, step=0.1)
    month = st.selectbox("Month of sampling", list(range(1, 13)), index=5)
with col2:
    know_no3 = st.checkbox("I know the nitrate value", value=True)
    no3 = st.number_input("Nitrate-N (mg N/L)", min_value=0.0, max_value=50.0, value=2.0, step=0.1,
                          disabled=not know_no3)
    know_nh3 = st.checkbox("I know the ammonia value", value=True)
    nh3 = st.number_input("Ammonia-N (mg N/L)", min_value=0.0, max_value=30.0, value=0.4, step=0.1,
                          disabled=not know_nh3)

st.subheader("Location (the model uses it - nearby lakes behave alike)")
lat = st.number_input("Latitude", value=bundle["latitude_default"], format="%.4f")
lon = st.number_input("Longitude", value=bundle["longitude_default"], format="%.4f")

if st.button("Check water quality"):
    row = pd.DataFrame([{
        "pH": ph,
        "NO3N": no3 if know_no3 else np.nan,
        "NH3N": nh3 if know_nh3 else np.nan,
        "month": month,
        "Latitude": lat,
        "Longitude": lon,
    }])[bundle["features"]]

    p_poor = float(model.predict_proba(row)[0, 1])
    if p_poor >= 0.5:
        st.error(f"Likely POOR for aquatic life  (probability {p_poor:.0%})")
    else:
        st.success(f"Likely GOOD for aquatic life  (probability of poor: {p_poor:.0%})")
    st.progress(min(max(p_poor, 0.0), 1.0))
    st.caption("This is a student project model. It is not an official water-safety test.")
