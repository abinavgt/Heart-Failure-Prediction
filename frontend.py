import streamlit as st
import pandas as pd
import joblib
import random

# --- Page Config ---
st.set_page_config(page_title="Aura Health", page_icon="❤️", layout="wide")

# --- Custom Styling ---
st.markdown("""
    <style>
    /* Sky Blue Background */
    .stApp { background-color: #E0F2FE; }
    
    /* Sidebar: Black with Red Border */
    [data-testid="stSidebar"] {
        background-color: #000000;
        color: white;
        border-right: 4px solid #EF4444;
    }
    
    /* Sidebar Header with Image */
    .sidebar-header {
        display: flex;
        align-items: center;
        justify-content: flex-start;
        gap: 12px;
        padding: 10px 0;
    }

    /* Absolute Top Title - BLACK COLOR */
    .top-title {
        text-align: center;
        color: #000000 !important;
        font-family: 'Helvetica Neue', sans-serif;
        font-weight: 800;
        font-size: 2.2em;
        margin-top: -30px;
        padding-bottom: 5px;
    }

    /* REDUCED HEART SIZE */
    .heart-container {
        display: flex;
        justify-content: center;
        align-items: center;
        padding: 0px 0 5px 0;
    }
    .pumping-heart {
        font-size: 140px;
        animation: pump 0.8s infinite;
        cursor: default;
    }
    @keyframes pump {
        0% { transform: scale(1); }
        15% { transform: scale(1.2); }
        30% { transform: scale(1); }
        45% { transform: scale(1.1); }
        60% { transform: scale(1); }
    }

    /* Prediction & Results Header */
    .prediction-header {
        color: #000000;
        text-align: center;
        font-weight: bold;
        letter-spacing: 2px;
        font-size: 1.2em;
        margin-top: 5px;
    }

    .results-wrapper {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        width: 100%;
    }

    /* DYNAMIC CLASS FOR COLOR */
    .prediction-text-healthy {
        color: #16A34A !important;
        font-size: 2.5em;
        font-weight: 800;
        margin: 5px 0;
    }
    
    .prediction-text-risk {
        color: #EF4444 !important;
        font-size: 2.5em;
        font-weight: 800;
        margin: 5px 0;
    }
    
    .thought-text {
        color: #000000 !important;
        font-style: italic;
        font-size: 1.6em;
        font-weight: 500;
        margin-top: 5px;
        padding: 0 10%;
    }

    .rest-details {
        color: #000000;
        opacity: 0.6;
        font-size: 0.95em;
        margin-top: 20px;
        font-family: monospace;
        border-top: 1px solid rgba(0,0,0,0.1);
        padding-top: 10px;
    }

    section[data-testid="stSidebar"] label { color: white !important; }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        background-color: #EF4444;
        color: white !important;
        font-weight: bold;
        border: none;
        height: 3.5em;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Load Assets ---
@st.cache_resource
def load_assets():
    return joblib.load('KNN_heart.pkl'), joblib.load('scaler.pkl'), joblib.load('columns.pkl')

model, scaler, model_columns = load_assets()

# --- Sidebar ---
with st.sidebar:
    st.markdown("""
        <div class='sidebar-header'>
            <img src='https://img.icons8.com/color/48/hospital-2.png' width='40'>
            <h2 style='margin:0; color: white; font-size: 1.5em;'>AURA HEALTH</h2>
        </div>
    """, unsafe_allow_html=True)
    st.write("---")
    
    # Sliders with updated ranges
    age = st.slider("Age", 1, 100, 45)
    sex = st.selectbox("Sex", ["M", "F"])
    cp = st.selectbox("Chest Pain Type", ["ASY", "ATA", "NAP", "TA"])
    rbp = st.slider("Resting Blood Pressure (mm Hg)", 0, 200, 120)
    chol = st.slider("Cholesterol (mg/dl)", 40, 600, 200)  # Range: 40 - 600
    mhr = st.slider("Max Heart Rate", 40, 220, 150)       # Range: 40 - 220
    peak = st.number_input("Oldpeak", 0.0, 6.0, 1.0)
    
    with st.expander("Additional Factors"):
        fbs = st.radio("Fasting Sugar > 120", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
        ecg = st.selectbox("ECG Result", ["Normal", "ST", "LVH"])
        angina = st.radio("Exercise Angina", ["N", "Y"])
        slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

    st.write("---")
    run_btn = st.button("EXECUTE ANALYSIS")

# --- Main Layout ---
st.markdown("<h1 class='top-title'>Heart Stroke Prediction</h1>", unsafe_allow_html=True)
st.markdown("<div class='heart-container'><div class='pumping-heart'>❤️</div></div>", unsafe_allow_html=True)
st.markdown("<p class='prediction-header'>AI PREDICTION</p>", unsafe_allow_html=True)

if run_btn:
    input_dict = {
        'Age': age, 'Sex': sex, 'ChestPainType': cp, 'RestingBP': rbp,
        'Cholesterol': chol, 'FastingBS': fbs, 'RestingECG': ecg,
        'MaxHR': mhr, 'ExerciseAngina': angina, 'Oldpeak': peak, 'ST_Slope': slope
    }
    df = pd.DataFrame([input_dict])
    
    # Preprocessing
    if rbp == 0: df['RestingBP'] = 132.40
    if chol == 0: df['Cholesterol'] = 244.64
    
    df_encoded = pd.get_dummies(df)
    df_final = df_encoded.reindex(columns=model_columns, fill_value=0)
    num_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    df_final[num_cols] = scaler.transform(df_final[num_cols])
    
    prediction = model.predict(df_final)[0]
    prob = model.predict_proba(df_final)[0]

    # Result Styling
    if prediction == 0:
        label, confidence = "HEALTHY", prob[0]
        text_class = "prediction-text-healthy"
        thought = random.choice([
            "Health is a state of complete harmony of the body, mind, and spirit.",
            "A healthy heart is a happy heart. Keep it pumping with joy!",
            "Every heartbeat is a gift. Nurture it."
        ])
    else:
        label, confidence = "HIGH RISK", prob[1]
        text_class = "prediction-text-risk"
        thought = random.choice([
            "Your heart is asking for a check-in. Please prioritize a clinical visit.",
            "Listen to your pulse; it's the rhythm of your life.",
            "Precaution is the best medicine."
        ])
    
    st.markdown(f"""
        <div class='results-wrapper'>
            <div class='{text_class}'>{label}: {confidence:.1%}</div>
            <div class='thought-text'>"{thought}"</div>
            <div class='rest-details'>
                PORTAL METRICS: AGE {age} | {sex} | BP {rbp} | HR {mhr} | CHOL {chol}<br>
                Aura Health Diagnostic Engine v2.0
            </div>
        </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("<p style='text-align: center; color: #16A34A; opacity: 0.6; font-size: 1.2em;'>Awaiting clinical data for diagnosis...</p>", unsafe_allow_html=True)