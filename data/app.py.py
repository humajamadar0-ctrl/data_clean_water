
import joblib
import numpy as np
import pandas as pd
from pathlib import Path 
import streamlit as st

st.set_page_config(page_title="Clean Water Data", page_icon="💧", layout="wide")

st.markdown("""
<style>
.stApp { background: linear-gradient(180deg, #F0F9FF 0%, #E0F7FA 100%); }
h1, h2, h3 { color: #0369A1; }
[data-testid="stMetric"] {
    background: white; padding: 16px; border-radius: 14px;
    box-shadow: 0 2px 10px rgba(8,145,178,.15);
}
.stButton > button {
    background: linear-gradient(90deg, #0891B2, #06B6D4);
    color: white; border: none; border-radius: 10px; padding: .5rem 1.4rem;
}
.stButton > button:hover { transform: translateY(-1px); }
</style>
""", unsafe_allow_html=True)

st.title("💧 Clean Water Data Dashboard")
st.caption("Explore water quality across regions")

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
