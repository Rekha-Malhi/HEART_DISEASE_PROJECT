# ============================================
# HEART DISEASE DETECTOR - UI
# AI Project - DUET
# ============================================

import streamlit as st
import numpy as np
import joblib

# ============================================
# LOAD MODEL AND SCALER
# ============================================

try:
    model = joblib.load('heart_model.pkl')
    scaler = joblib.load('scaler.pkl')
except FileNotFoundError:
    st.error("❌ Model files not found! Please run heart_project.py first.")
    st.stop()

# ============================================
# PAGE SETUP
# ============================================

st.set_page_config(
    page_title="Heart Disease Detector",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Disease Detector")
st.write("Enter the patient details below to predict heart disease risk.")
st.write("---")

# ============================================
# INPUT SECTION
# ============================================

st.subheader("🧑 Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age", 
        min_value=1, max_value=120, value=45
    )
    
    trestbps = st.number_input(
        "Resting Blood Pressure (mm Hg)", 
        min_value=80, max_value=200, value=120
    )
    
    restecg = st.selectbox(
        "Resting ECG Result",
        options=[0, 1, 2],
        format_func=lambda x: {
            0: "Normal",
            1: "ST-T Wave Abnormality",
            2: "Left Ventricular Hypertrophy"
        }[x]
    )
    
    oldpeak = st.number_input(
        "ST Depression (Oldpeak)", 
        min_value=0.0, max_value=10.0, 
        value=1.0, step=0.1
    )
    
    ca = st.selectbox(
        "Number of Major Vessels (0-4)",
        options=[0, 1, 2, 3, 4]
    )

with col2:
    chol = st.number_input(
        "Cholesterol Level (mg/dl)", 
        min_value=100, max_value=600, value=200
    )
    
    thalach = st.number_input(
        "Maximum Heart Rate Achieved", 
        min_value=60, max_value=250, value=150
    )
    
    slope = st.selectbox(
        "Slope of Peak Exercise ST Segment",
        options=[0, 1, 2],
        format_func=lambda x: {
            0: "Upsloping",
            1: "Flat",
            2: "Downsloping"
        }[x]
    )
    
    fbs = st.radio(
        "Fasting Blood Sugar > 120 mg/dl?",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )
    
    exang = st.radio(
        "Exercise Induced Angina?",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

st.write("---")
st.subheader("📋 Additional Details")

col3, col4 = st.columns(2)

with col3:
    cp = st.selectbox(
        "Chest Pain Type",
        options=[0, 1, 2, 3],
        format_func=lambda x: {
            0: "Typical Angina",
            1: "Atypical Angina",
            2: "Non-Anginal Pain",
            3: "Asymptomatic"
        }[x]
    )
    
    sex = st.radio(
        "Sex",
        options=[0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male"
    )

with col4:
    thal = st.selectbox(
        "Thalassemia",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "Normal",
            2: "Fixed Defect",
            3: "Reversible Defect"
        }[x]
    )

st.write("---")

# ============================================
# PREDICTION SECTION
# ============================================

if st.button("🔍 Predict Heart Disease Risk", use_container_width=True):

    # Exact same order as training: 13 features
    input_data = np.array([[
        age, sex, cp, trestbps, chol, fbs,
        restecg, thalach, exang, oldpeak, slope, ca, thal
    ]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    st.write("---")
    st.subheader("📊 Result")

    if prediction == 1:
        st.error("⚠️ Heart Disease Detected")
        st.write(f"**Confidence:** {probability[1] * 100:.1f}%")
        st.progress(float(probability[1]))
        st.warning("Please consult a cardiologist immediately.")
    else:
        st.success("✅ No Heart Disease Detected")
        st.write(f"**Confidence:** {probability[0] * 100:.1f}%")
        st.progress(float(probability[0]))
        st.info("Keep maintaining a healthy lifestyle! 💪")

    # Show input summary
    with st.expander("📄 View Input Summary"):
        st.write({
            "Age": age,
            "Sex": "Male" if sex == 1 else "Female",
            "Chest Pain Type": cp,
            "Resting BP": trestbps,
            "Cholesterol": chol,
            "Fasting Blood Sugar > 120": "Yes" if fbs == 1 else "No",
            "Resting ECG": restecg,
            "Max Heart Rate": thalach,
            "Exercise Angina": "Yes" if exang == 1 else "No",
            "ST Depression": oldpeak,
            "ST Slope": slope,
            "Major Vessels": ca,
            "Thalassemia": thal
        })