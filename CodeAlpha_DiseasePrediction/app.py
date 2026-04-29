# app.py - Unified Disease Risk Predictor with Color-Coded Results
import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ------------------------------
# Load all models and scalers
# ------------------------------
@st.cache_resource
def load_all():
    model_hd = joblib.load("models/Heart_Disease_best_model.pkl")
    scaler_hd = joblib.load("models/Heart_Disease_scaler.pkl")
    model_dia = joblib.load("models/Diabetes_best_model.pkl")
    scaler_dia = joblib.load("models/Diabetes_scaler.pkl")
    model_ca = joblib.load("models/Breast_Cancer_30feat_model.pkl")
    scaler_ca = joblib.load("models/Breast_Cancer_30feat_scaler.pkl")
    benign_medians = joblib.load("models/benign_medians.pkl")
    
    heart_medians = {'cp': 0.0, 'fbs': 0.0, 'restecg': 1.0, 'thalach': 150.0,
                     'exang': 0.0, 'oldpeak': 0.0, 'slope': 1.0, 'ca': 0.0, 'thal': 2.0}
    dia_medians = {'pregnancies': 3.0, 'skinthickness': 23.0, 'insulin': 30.5, 'dpf': 0.3725}
    
    return (model_hd, scaler_hd, model_dia, scaler_dia,
            model_ca, scaler_ca, benign_medians,
            heart_medians, dia_medians)

(model_hd, scaler_hd, model_dia, scaler_dia,
 model_ca, scaler_ca, benign_medians,
 heart_medians, dia_medians) = load_all()

# ------------------------------
# Prediction functions
# ------------------------------
def predict_heart(age, sex, bp, chol):
    inp = pd.DataFrame([{
        'age': age, 'sex': sex, 'cp': heart_medians['cp'], 'trestbps': bp,
        'chol': chol, 'fbs': heart_medians['fbs'], 'restecg': heart_medians['restecg'],
        'thalach': heart_medians['thalach'], 'exang': heart_medians['exang'],
        'oldpeak': heart_medians['oldpeak'], 'slope': heart_medians['slope'],
        'ca': heart_medians['ca'], 'thal': heart_medians['thal']
    }])
    X_scaled = scaler_hd.transform(inp)
    return model_hd.predict_proba(X_scaled)[0][1]

def predict_diabetes(age, bmi, bp, glucose):
    inp = pd.DataFrame([{
        'pregnancies': dia_medians['pregnancies'], 'glucose': glucose,
        'bloodpressure': bp, 'skinthickness': dia_medians['skinthickness'],
        'insulin': dia_medians['insulin'], 'bmi': bmi,
        'dpf': dia_medians['dpf'], 'age': age
    }])
    X_scaled = scaler_dia.transform(inp)
    return model_dia.predict_proba(X_scaled)[0][1]

def predict_breast_cancer(worst_area, worst_concave_points, mean_concave_points,
                          worst_radius, worst_perimeter):
    features = benign_medians.copy()
    features['worst area'] = worst_area
    features['worst concave points'] = worst_concave_points
    features['mean concave points'] = mean_concave_points
    features['worst radius'] = worst_radius
    features['worst perimeter'] = worst_perimeter
    feature_order = scaler_ca.feature_names_in_
    input_vector = [features[name] for name in feature_order]
    input_scaled = scaler_ca.transform([input_vector])
    return model_ca.predict_proba(input_scaled)[0][0]

# ------------------------------
# Streamlit UI
# ------------------------------
st.set_page_config(page_title="Multi-Disease Predictor", page_icon="🏥", layout="centered")
st.title("🏥 Unified Disease Risk Predictor")
st.markdown("Enter your health metrics – the app predicts **Heart Disease**, **Diabetes**, and **Breast Cancer** risks at once.")

with st.form("prediction_form"):
    st.subheader("📋 Basic Vitals (Heart & Diabetes)")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=0, max_value=120, value=50)
        sex = st.radio("Sex", ["Female", "Male"], horizontal=True)
        sex_val = 1 if sex == "Male" else 0
        bmi = st.number_input("BMI", min_value=0.0, value=25.0, step=0.1)
    with col2:
        bp = st.number_input("Blood Pressure (mm Hg)", min_value=0, value=120)
        glucose = st.number_input("Glucose (mg/dL)", min_value=0, value=100)
        chol = st.number_input("Cholesterol (mg/dL)", min_value=0, value=200)

    st.subheader("🎗️ Breast Cancer (5 key measurements)")
    st.caption("Default values are average benign levels. Adjust to see risk change.")
    col3, col4 = st.columns(2)
    with col3:
        worst_area = st.number_input("Worst area", value=550.0, step=10.0)
        worst_concave_points = st.number_input("Worst concave points", value=0.07, step=0.01)
        mean_concave_points = st.number_input("Mean concave points", value=0.02, step=0.01)
    with col4:
        worst_radius = st.number_input("Worst radius", value=13.5, step=0.5)
        worst_perimeter = st.number_input("Worst perimeter", value=87.0, step=5.0)

    submitted = st.form_submit_button("🔍 Predict All Risks", use_container_width=True)

if submitted:
    hd_risk = predict_heart(age, sex_val, bp, chol)
    dia_risk = predict_diabetes(age, bmi, bp, glucose)
    ca_risk = predict_breast_cancer(worst_area, worst_concave_points, mean_concave_points,
                                    worst_radius, worst_perimeter)
    
    st.divider()
    st.subheader("📊 Prediction Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### ❤️HeartDisease")
        st.metric("Risk", f"{hd_risk*100:.1f}%")
        if hd_risk > 0.5:
            st.error("⚠️ High risk – consult a doctor")
        else:
            st.success("✅ Low risk")
        st.progress(hd_risk)
    
    with col2:
        st.markdown("### 🩸 Diabetes")
        st.metric("Risk", f"{dia_risk*100:.1f}%")
        if dia_risk > 0.5:
            st.error("⚠️ High risk – consult a doctor")
        else:
            st.success("✅ Low risk")
        st.progress(dia_risk)
    
    with col3:
        st.markdown("### 🎗️ Breast Cancer")
        st.metric("Risk", f"{ca_risk*100:.1f}%")
        if ca_risk > 0.5:
            st.error("⚠️ High risk – consult a doctor")
        else:
            st.success("✅ Low risk")
        st.progress(ca_risk)