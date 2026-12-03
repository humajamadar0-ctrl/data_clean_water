import calendar
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Clean Water Check", page_icon="💧", layout="wide")

# ------------------------------------------------------------------ STYLE
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,800&family=DM+Sans:wght@400;500;700&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #EAF7F8; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.2rem; max-width: 1100px; }

/* Hero */
.hero {
  position: relative; overflow: hidden; border-radius: 28px;
  padding: 48px 44px 86px; margin-bottom: 26px; color: #fff;
  background: linear-gradient(135deg, #062A3F 0%, #0E7C86 55%, #5CE1E6 100%);
}
.hero h1 {
  font-family: 'Fraunces', serif; font-weight: 800; font-size: 3rem;
  line-height: 1.1; margin: 0 0 10px; color: #fff;
}
.hero p { font-size: 1.1rem; max-width: 560px; opacity: .92; margin: 0; }
.hero .drop {
  position: absolute; right: 52px; top: 22px; font-size: 6.5rem;
  animation: bob 4s ease-in-out infinite;
}
.wave {
  position: absolute; left: 0; bottom: 0; width: 200%; height: 66px;
  background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 120' preserveAspectRatio='none'><path d='M0,60 C150,110 350,10 600,60 C850,110 1050,10 1200,60 L1200,120 L0,120 Z' fill='%23EAF7F8'/></svg>") repeat-x;
  background-size: 50% 100%;
  animation: slide 9s linear infinite;
}
@keyframes slide { to { transform: translateX(-50%); } }
@keyframes bob { 50% { transform: translateY(-12px); } }
@media (prefers-reduced-motion: reduce) { .wave, .hero .drop { animation: none; } }

/* Section headings */
.sec { font-family: 'Fraunces', serif; font-weight: 800; font-size: 1.45rem;
       color: #062A3F; margin: 0 0 4px; }
.sec-sub { color: #3F6C7A; font-size: .95rem; margin-bottom: 8px; }

/* Bordered input panels */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: #fff; border: 0 !important; border-radius: 22px;
  box-shadow: 0 4px 18px rgba(14,124,134,.12);
}

/* Inputs */
.stNumberInput input, .stSelectbox div[data-baseweb="select"] > div {
  border-radius: 10px;
}
label, .stCheckbox span { color: #062A3F !important; font-weight: 500; }

/* Button */
.stButton > button {
  background: #F2603C; color: #fff; border: 0; border-radius: 14px;
  padding: .75rem 2rem; font-weight: 700; font-size: 1.05rem; width: 100%;
}
.stButton > button:hover { background: #D94E2B; color: #fff; }
.stButton > button:focus-visible { outline: 3px solid #5CE1E6; outline-offset: 2px; }

/* Result card */
.result { border-radius: 24px; padding: 30px 34px; color: #fff; margin-top: 18px; }
.result.good { background: linear-gradient(135deg, #0E8F5A, #6EE7A0); }
.result.poor { background: linear-gradient(135deg, #D6422B, #FFA06B); }
.result .big { font-family: 'Fraunces', serif; font-weight: 800; font-size: 2.2rem; }
.result .sub { font-size: 1.05rem; opacity: .95; margin-bottom: 16px; }
.bar { background: rgba(255,255,255,.35); border-radius: 999px; height: 16px; overflow: hidden; }
.bar > div { background: #fff; height: 100%; border-radius: 999px; }
.bar-lbl { display: flex; justify-content: space-between; font-size: .85rem;
           margin-top: 6px; opacity: .95; }

/* Sidebar */
[data-testid="stSidebar"] { background: #062A3F; }
[data-testid="stSidebar"] * { color: #E6FAFB !important; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ MODEL
@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "water_quality_model.joblib"
    return joblib.load(model_path)

bundle = load_model()
model = bundle["model"]

# ------------------------------------------------------------------ SIDEBAR
with st.sidebar:
    st.markdown("## 💧 About")
    st.write("Enter a few lake measurements and the model estimates whether the "
             "water is likely to be good or poor for aquatic life.")
    st.markdown("**Tips**")
    st.write("- Not sure about nitrate or ammonia? Untick the box and the model will cope.")
    st.write("- Location matters: nearby lakes tend to behave alike.")
    st.caption("Student project. Not an official water-safety tool.")

# ------------------------------------------------------------------ HERO
st.markdown("""
<div class="hero">
  <div class="drop">💧</div>
  <h1>Is this water healthy<br>for aquatic life?</h1>
  <p>Enter your sample details below and get an instant estimate from our trained model.</p>
  <div class="wave"></div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ INPUTS
col1, col2 = st.columns(2, gap="large")

with col1:
    with st.container(border=True):
        st.markdown('<div class="sec">Sample details</div>'
                    '<div class="sec-sub">When and how acidic</div>', unsafe_allow_html=True)
        ph = st.number_input("pH", min_value=4.0, max_value=10.0, value=7.5, step=0.1,
                             help="Typical lake water is between 6.5 and 8.5.")
        month = st.selectbox("Month of sampling", list(range(1, 13)), index=5,
                             format_func=lambda m: calendar.month_name[m])

    with st.container(border=True):
        st.markdown('<div class="sec">Location</div>'
                    '<div class="sec-sub">The model uses it because nearby lakes behave alike</div>',
                    unsafe_allow_html=True)
        lc1, lc2 = st.columns(2)
        lat = lc1.number_input("Latitude", value=bundle["latitude_default"], format="%.4f")
        lon = lc2.number_input("Longitude", value=bundle["longitude_default"], format="%.4f")

with col2:
    with st.container(border=True):
        st.markdown('<div class="sec">Nutrients</div>'
                    '<div class="sec-sub">Leave a value out if you don\'t have it</div>',
                    unsafe_allow_html=True)
        know_no3 = st.checkbox("I know the nitrate value", value=True)
        no3 = st.number_input("Nitrate-N (mg N/L)", min_value=0.0, max_value=50.0,
                              value=2.0, step=0.1, disabled=not know_no3)
        know_nh3 = st.checkbox("I know the ammonia value", value=True)
        nh3 = st.number_input("Ammonia-N (mg N/L)", min_value=0.0, max_value=30.0,
                              value=0.4, step=0.1, disabled=not know_nh3)

st.write("")
check = st.button("💧 Check water quality")

# ------------------------------------------------------------------ RESULT
if check:
    row = pd.DataFrame([{
        "pH": ph,
        "NO3N": no3 if know_no3 else np.nan,
        "NH3N": nh3 if know_nh3 else np.nan,
        "month": month,
        "Latitude": lat,
        "Longitude": lon,
    }])[bundle["features"]]

    with st.spinner("Analysing your sample..."):
        p_poor = float(model.predict_proba(row)[0, 1])
    p_poor = min(max(p_poor, 0.0), 1.0)

    if p_poor >= 0.5:
        cls, title = "poor", "Likely POOR for aquatic life"
        sub = f"The model puts the probability of poor quality at {p_poor:.0%}."
    else:
        cls, title = "good", "Likely GOOD for aquatic life"
        sub = f"The model puts the probability of poor quality at only {p_poor:.0%}."

    st.markdown(f"""
    <div class="result {cls}">
      <div class="big">{title}</div>
      <div class="sub">{sub}</div>
      <div class="bar"><div style="width:{p_poor*100:.0f}%"></div></div>
      <div class="bar-lbl"><span>0% poor</span><span>{p_poor:.0%}</span><span>100% poor</span></div>
    </div>
    """, unsafe_allow_html=True)

    missing = [n for n, k in (("nitrate", know_no3), ("ammonia", know_nh3)) if not k]
    if missing:
        st.info("Estimated without: " + " and ".join(missing) +
                ". Adding it will usually give a more reliable result.")

    st.caption("This is a student project model. It is not an official water-safety "
               "assessment, so please follow local guidance for real decisions.")

