import streamlit as st
import joblib
import numpy as np
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #080b14;
}

.main { background: #080b14; }
.block-container { padding: 2.5rem 2rem 5rem; max-width: 820px; }
#MainMenu, footer, header { visibility: hidden; }

/* ── Vivid ambient glow background ── */
.main::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        radial-gradient(ellipse 55% 40% at 15% 10%, rgba(0,255,210,0.10) 0%, transparent 60%),
        radial-gradient(ellipse 50% 38% at 88% 15%, rgba(255,0,200,0.10) 0%, transparent 55%),
        radial-gradient(ellipse 45% 35% at 50% 90%, rgba(90,0,255,0.12) 0%, transparent 55%);
    pointer-events: none;
    z-index: 0;
}

/* ── Hero ── */
.hero {
    padding: 3.5rem 0 2rem;
    display: flex;
    align-items: flex-start;
    gap: 1.8rem;
}
.hero-mark {
    flex-shrink: 0;
    width: 74px;
    height: 74px;
    background: linear-gradient(135deg, #00ffd2 0%, #0088ff 100%);
    border-radius: 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 2.1rem;
    box-shadow: 0 0 28px rgba(0,255,210,0.45), 0 0 60px rgba(0,136,255,0.2);
}
.hero-eyebrow {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #00ffd2;
    margin-bottom: 0.35rem;
}
.hero-title {
    font-family: 'Exo 2', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    line-height: 1.08;
    margin: 0 0 0.5rem;
    letter-spacing: -0.5px;
    background: linear-gradient(90deg, #ffffff 0%, #a0e8ff 60%, #00ffd2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-sub { color: #5a7a9a; font-size: 0.95rem; font-weight: 300; }

/* ── Divider ── */
.ruled-line {
    height: 1px;
    background: linear-gradient(to right, #00ffd2 0%, #0055ff 40%, transparent 100%);
    margin: 0.5rem 0 2rem;
    box-shadow: 0 0 8px rgba(0,255,210,0.3);
}

/* ── Section labels ── */
.section-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #00ffd2;
    margin: 2rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 10px;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(to right, #00ffd240, transparent);
}

/* ── Input card ── */
.input-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(0,255,210,0.18);
    border-radius: 20px;
    padding: 1.8rem 2rem;
    box-shadow: 0 0 40px rgba(0,255,210,0.05), inset 0 1px 0 rgba(255,255,255,0.05);
    margin-bottom: 1.2rem;
}

/* ── Widget labels ── */
.stNumberInput label, .stSlider label {
    color: #8ab8d0 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stNumberInput [data-testid="stWidgetLabel"] p,
.stSlider [data-testid="stWidgetLabel"] p {
    font-size: 0.82rem !important;
    color: #8ab8d0 !important;
}

/* ── Number inputs ── */
.stNumberInput input {
    background: rgba(0,20,40,0.7) !important;
    border: 1.5px solid rgba(0,200,255,0.25) !important;
    color: #e0f8ff !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    font-weight: 500 !important;
}
.stNumberInput input:focus {
    border-color: #00ffd2 !important;
    box-shadow: 0 0 0 3px rgba(0,255,210,0.15), 0 0 12px rgba(0,255,210,0.2) !important;
}

/* ── Predict button ── */
div[data-testid="stButton"] > button {
    width: 100%;
    background: linear-gradient(135deg, #ff00c8 0%, #7700ff 50%, #0088ff 100%);
    color: #fff;
    border: none;
    border-radius: 14px;
    padding: 0.95rem 2rem;
    font-family: 'Exo 2', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    cursor: pointer;
    transition: all 0.25s ease;
    margin-top: 0.8rem;
    box-shadow: 0 0 30px rgba(119,0,255,0.5), 0 0 60px rgba(255,0,200,0.2);
}
div[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) scale(1.01);
    box-shadow: 0 0 40px rgba(119,0,255,0.7), 0 0 80px rgba(255,0,200,0.3);
}
div[data-testid="stButton"] > button:active {
    transform: translateY(0) scale(0.99);
}

/* ── Result boxes ── */
.result-wrap {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 1.5rem;
    align-items: center;
    border-radius: 20px;
    padding: 2rem 2rem 1.8rem;
    margin-top: 1.5rem;
    animation: slideUp 0.45s cubic-bezier(0.22,1,0.36,1);
}
@keyframes slideUp {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
}
.result-positive {
    background: rgba(255,20,80,0.08);
    border: 1.5px solid rgba(255,50,100,0.5);
    box-shadow: 0 0 40px rgba(255,20,80,0.2), inset 0 1px 0 rgba(255,100,130,0.1);
}
.result-negative {
    background: rgba(0,255,130,0.06);
    border: 1.5px solid rgba(0,255,130,0.35);
    box-shadow: 0 0 40px rgba(0,255,130,0.12), inset 0 1px 0 rgba(0,255,130,0.08);
}
.result-icon-circle {
    width: 66px;
    height: 66px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.9rem;
    flex-shrink: 0;
}
.result-positive .result-icon-circle {
    background: rgba(255,20,80,0.15);
    box-shadow: 0 0 20px rgba(255,20,80,0.3);
}
.result-negative .result-icon-circle {
    background: rgba(0,255,130,0.12);
    box-shadow: 0 0 20px rgba(0,255,130,0.25);
}
.result-label {
    font-family: 'Exo 2', sans-serif;
    font-size: 1.55rem;
    font-weight: 800;
    margin-bottom: 0.3rem;
    line-height: 1.2;
}
.result-positive .result-label { color: #ff6090; }
.result-negative .result-label { color: #00ff88; }
.result-detail { font-size: 0.88rem; font-weight: 300; line-height: 1.6; color: #7090b0; }

/* ── Probability bars ── */
.prob-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(0,200,255,0.12);
    border-radius: 16px;
    padding: 1.4rem 1.8rem;
    margin-bottom: 1.2rem;
}
.prob-row { display: flex; align-items: center; gap: 14px; margin: 0.7rem 0; }
.prob-lbl { color: #6888a8; font-size: 0.8rem; font-weight: 500; width: 96px; text-align: right; }
.prob-bar-bg {
    flex: 1; height: 10px; border-radius: 99px;
    background: rgba(255,255,255,0.06); overflow: hidden;
}
.prob-bar-fill { height: 100%; border-radius: 99px; }
.prob-val { color: #c0e0ff; font-size: 0.82rem; font-weight: 600; width: 40px; }

/* ── Badge summary ── */
.badge-grid { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 0.8rem; }
.badge {
    background: rgba(0,200,255,0.07);
    border: 1px solid rgba(0,200,255,0.2);
    border-radius: 10px;
    padding: 5px 14px;
    font-size: 0.76rem;
    font-weight: 500;
    color: #90c8e8;
}
.badge span { color: #00ffd2; margin-right: 4px; font-weight: 600; }

/* ── Footer ── */
.footer-note {
    text-align: center;
    color: #2a4a6a;
    font-size: 0.73rem;
    font-weight: 300;
    margin-top: 3.5rem;
    letter-spacing: 0.03em;
}

[data-testid="column"] { padding: 0 8px; }
</style>
""", unsafe_allow_html=True)


# ── Load model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("diabetes.pkl")

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error = str(e)


# ── Hero ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-mark">🩺</div>
  <div class="hero-text">
    <div class="hero-eyebrow">Clinical Screening Tool</div>
    <h1 class="hero-title">Diabetes Risk Predictor</h1>
    <p class="hero-sub">Enter patient values below — results are instant.</p>
  </div>
</div>
<div class="ruled-line"></div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.error(f"⚠️ Could not load model: {load_error}")
    st.stop()


# ── Inputs ─────────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Patient Parameters</div>', unsafe_allow_html=True)
st.markdown('<div class="input-card">', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    Pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1,
                                   help="Number of times pregnant")
    BloodPressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=130, value=72,
                                     help="Diastolic blood pressure")
    Insulin = st.number_input("Insulin (µU/mL)", min_value=0, max_value=900, value=80,
                               help="2-Hour serum insulin")
    DiabetesPedigreeFunction = st.number_input("Pedigree Function", min_value=0.0, max_value=3.0,
                                                value=0.47, step=0.01, format="%.3f",
                                                help="Diabetes pedigree function")
with col2:
    Glucose = st.number_input("Glucose (mg/dL)", min_value=0, max_value=300, value=120,
                               help="Plasma glucose concentration")
    SkinThickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20,
                                     help="Triceps skin fold thickness")
    BMI = st.number_input("BMI (kg/m²)", min_value=0.0, max_value=70.0, value=31.0,
                           step=0.1, format="%.1f", help="Body mass index")
    Age = st.number_input("Age (years)", min_value=1, max_value=120, value=33, step=1,
                           help="Age in years")

st.markdown('</div>', unsafe_allow_html=True)

predict_clicked = st.button("Run Prediction →")


# ── Results ────────────────────────────────────────────────────────────────
if predict_clicked:
    features = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                          Insulin, BMI, DiabetesPedigreeFunction, Age]])
    prediction     = model.predict(features)[0]
    probabilities  = model.predict_proba(features)[0]
    prob_no        = probabilities[0]
    prob_yes       = probabilities[1]

    st.markdown('<div class="section-label">Prediction Result</div>', unsafe_allow_html=True)

    if prediction == 1:
        st.markdown(f"""
        <div class="result-wrap result-positive">
          <div class="result-icon-circle">⚠️</div>
          <div>
            <div class="result-label">High Diabetes Risk</div>
            <div class="result-detail">
              Model confidence: <strong style="color:#f5f2ee">{prob_yes*100:.1f}%</strong> probability of diabetes.
              Please refer patient to a healthcare professional for clinical evaluation.
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-wrap result-negative">
          <div class="result-icon-circle">✓</div>
          <div>
            <div class="result-label">Low Diabetes Risk</div>
            <div class="result-detail">
              Model confidence: <strong style="color:#1a1410">{prob_no*100:.1f}%</strong> probability of no diabetes.
              Encourage patient to maintain healthy lifestyle habits.
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # Probability bars
    st.markdown('<div class="section-label">Confidence Breakdown</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="prob-card">
      <div class="prob-row">
        <span class="prob-lbl">No Diabetes</span>
        <div class="prob-bar-bg">
          <div class="prob-bar-fill" style="width:{prob_no*100:.1f}%;background:linear-gradient(90deg,#2d6a4f,#52b788);"></div>
        </div>
        <span class="prob-val">{prob_no*100:.1f}%</span>
      </div>
      <div class="prob-row">
        <span class="prob-lbl">Diabetes</span>
        <div class="prob-bar-bg">
          <div class="prob-bar-fill" style="width:{prob_yes*100:.1f}%;background:linear-gradient(90deg,#9d2a1a,#e05c3a);"></div>
        </div>
        <span class="prob-val">{prob_yes*100:.1f}%</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Input summary
    st.markdown('<div class="section-label">Input Summary</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="badge-grid">
      <div class="badge"><span>Pregnancies</span>{Pregnancies}</div>
      <div class="badge"><span>Glucose</span>{Glucose} mg/dL</div>
      <div class="badge"><span>Blood Pressure</span>{BloodPressure} mmHg</div>
      <div class="badge"><span>Skin Thickness</span>{SkinThickness} mm</div>
      <div class="badge"><span>Insulin</span>{Insulin} µU/mL</div>
      <div class="badge"><span>BMI</span>{BMI}</div>
      <div class="badge"><span>Pedigree</span>{DiabetesPedigreeFunction:.3f}</div>
      <div class="badge"><span>Age</span>{Age} yrs</div>
    </div>
    """, unsafe_allow_html=True)


# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer-note">
  Gaussian Naïve Bayes Classifier &nbsp;·&nbsp; Educational use only &nbsp;·&nbsp; Not a substitute for medical advice
</div>
""", unsafe_allow_html=True)