import streamlit as st
import numpy as np
import pickle
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="",
    layout="centered",
)

# ── Soft pastel styling ───────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Background */
    .stApp { background-color: #f8f4ff; }

    /* Main container card */
    .main-card {
        background: #ffffff;
        border-radius: 20px;
        padding: 2rem 2.5rem;
        box-shadow: 0 4px 24px rgba(180,160,220,0.13);
        margin-bottom: 1.5rem;
    }

    /* Header */
    .header-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #7c5cbf;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .header-sub {
        text-align: center;
        color: #a08dc0;
        font-size: 1rem;
        margin-bottom: 1.8rem;
    }

    /* Slider labels */
    .stSlider > label { color: #6a5a8e !important; font-weight: 500; }

    /* Predict button */
    .stButton > button {
        background: linear-gradient(135deg, #b8a0e8, #e8b4d4);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 2.5rem;
        font-size: 1.05rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        transition: opacity 0.2s;
        width: 100%;
        margin-top: 0.5rem;
    }
    .stButton > button:hover { opacity: 0.88; }

    /* Result boxes */
    .result-box {
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        margin-top: 1rem;
    }
    .result-setosa     { background: #fff0f6; border: 1.5px solid #f4b8d4; }
    .result-versicolor { background: #f0f7ff; border: 1.5px solid #a8cff4; }
    .result-virginica  { background: #f0fff5; border: 1.5px solid #90dbb8; }

    .species-name {
        font-size: 1.7rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .species-setosa     { color: #d4547a; }
    .species-versicolor { color: #4a7abf; }
    .species-virginica  { color: #2e9e6b; }

    .species-desc { color: #7a7a9a; font-size: 0.92rem; }

    /* Divider */
    hr { border: none; border-top: 1.5px solid #e8e0f4; margin: 1.2rem 0; }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
MODEL_PATH = "model.pickle"

@st.cache_resource
def load_model(path):
    with open(path, "rb") as f:
        m = pickle.load(f)
    # Validate it's actually an Iris-compatible model (4 features)
    test = np.array([[5.1, 3.5, 1.4, 0.2]])
    try:
        m.predict(test)
        return m
    except Exception:
        return None  # to wrong model 

model = None
model_error = None
if os.path.exists(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        model_error = str(e)

# Species metadata
SPECIES = {
    0: {
        "name": "Iris Setosa",
        "emoji": "",
        "css_class": "result-setosa",
        "name_class": "species-setosa",
        "desc": "Small, delicate flowers with short, wide petals. Common in arctic and subarctic regions.",
    },
    1: {
        "name": "Iris Versicolor",
        "emoji": "",
        "css_class": "result-versicolor",
        "name_class": "species-versicolor",
        "desc": "Medium-sized flowers found in meadows and along streams. Known as the Blue Flag Iris.",
    },
    2: {
        "name": "Iris Virginica",
        "emoji": "",
        "css_class": "result-virginica",
        "name_class": "species-virginica",
        "desc": "Larger flowers with long petals. Native to eastern North America, often near water.",
    },
}

# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-card">', unsafe_allow_html=True)

st.markdown('<div class="header-title"> Iris Flower Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="header-sub">Enter the flower measurements below to identify the species</div>', unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider(" Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
    sepal_width  = st.slider(" Sepal Width (cm)",  2.0, 4.5, 3.0, 0.1)

with col2:
    petal_length = st.slider(" Petal Length (cm)", 1.0, 7.0, 3.8, 0.1)
    petal_width  = st.slider(" Petal Width (cm)",  0.1, 2.5, 1.2, 0.1)

st.markdown("<br>", unsafe_allow_html=True)

predict_clicked = st.button(" Predict Species")

if predict_clicked:
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    if model is None:
        # Fallback: simple rule-based classifier (mirrors sklearn's Iris decision boundaries)
        if petal_length < 2.5:
            pred = 0
        elif petal_length < 4.9 and petal_width < 1.7:
            pred = 1
        else:
            pred = 2

    else:
        pred = int(model.predict(features)[0])
        pred = max(0, min(2, pred))

    sp = SPECIES[pred]

    st.markdown(
        f"""
        <div class="result-box {sp['css_class']}">
            <div style="font-size:2.5rem">{sp['emoji']}</div>
            <div class="species-name {sp['name_class']}">{sp['name']}</div>
            <div class="species-desc">{sp['desc']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<hr>", unsafe_allow_html=True)

    with st.expander(" Input Summary"):
        st.markdown(f"""
        | Feature | Value |
        |---|---|
        | Sepal Length | `{sepal_length} cm` |
        | Sepal Width  | `{sepal_width} cm`  |
        | Petal Length | `{petal_length} cm` |
        | Petal Width  | `{petal_width} cm`  |
        """)

st.markdown('</div>', unsafe_allow_html=True)

st.markdown(
    '<p style="text-align:center;color:#c0b8d8;font-size:0.8rem;margin-top:1rem">'
    'build by Ramah Alharbi'
    '</p>',
    unsafe_allow_html=True,
)