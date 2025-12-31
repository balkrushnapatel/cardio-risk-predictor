import streamlit as st
import pickle
import numpy as np
import pandas as pd

# 1. LOAD ASSETS
@st.cache_resource 
def load_assets():
    try:
        # Loading your specifically named model and scaler
        with open('model.pkl', 'rb') as m:
            model = pickle.load(m)
        with open('scaler.pkl', 'rb') as s:
            scaler = pickle.load(s)
        return model, scaler
    except FileNotFoundError:
        st.error("Error: 'model.pkl' or 'scaler.pkl' not found.")
        return None, None

model, scaler = load_assets()

# 2. UI HEADER
st.set_page_config(page_title="CardioCare AI", page_icon="❤️")
st.title("❤️ Cardiovascular Disease Prediction")
st.markdown("Enter patient details to analyze cardiovascular risk based on your trained model.")

# 3. INPUT FORM
col1, col2 = st.columns(2)

with col1:
    age_yrs = st.number_input("Age (Years)", 1, 110, 30)
    gender = st.selectbox("Gender", [1, 2], format_func=lambda x: "Female (1)" if x==1 else "Male (2)")
    height = st.number_input("Height (cm)", 50, 250, 165)
    weight = st.number_input("Weight (kg)", 20, 250, 65)
    ap_hi = st.number_input("Systolic BP (ap_hi)", 50, 250, 115)

with col2:
    ap_lo = st.number_input("Diastolic BP (ap_lo)", 30, 150, 75)
    chol = st.selectbox("Cholesterol", [1, 2, 3], help="1: Normal, 2: Above Normal, 3: High")
    gluc = st.selectbox("Glucose", [1, 2, 3])
    smoke = st.radio("Smoking?", [0, 1], format_func=lambda x: "No" if x==0 else "Yes", horizontal=True)
    alco = st.radio("Alcohol?", [0, 1], format_func=lambda x: "No" if x==0 else "Yes", horizontal=True)
    active = st.radio("Physically Active?", [0, 1], format_func=lambda x: "No" if x==0 else "Yes", horizontal=True)

# 4. PREDICTION LOGIC
if st.button("Analyze Risk", type="primary", use_container_width=True):
    if model is not None:
        # A. CALCULATE BMI (Required as your 10th feature)
        # Formula: weight / (height in meters)^2
        bmi = weight / ((height / 100) ** 2)
        
        # B. FEATURE ALIGNMENT (Matches your screenshot exactly)
        # Order: gender, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active, age_years, bmi
        input_data = [
            gender, 
            ap_hi, 
            ap_lo, 
            chol, 
            gluc, 
            smoke, 
            alco, 
            active, 
            age_yrs, 
            bmi
        ]
        
        features = np.array([input_data])
        
        try:
            # C. SCALE AND PREDICT
            scaled_features = scaler.transform(features)
            prediction = model.predict(scaled_features)
            
            # Probability display
            prob = model.predict_proba(scaled_features)[0][1] * 100
            
            st.divider()
            if prediction[0] == 1:
                st.error(f"### Result: High Risk Detected")
                st.write(f"**Risk Probability:** {prob:.1f}%")
            else:
                st.success(f"### Result: Low Risk Detected")
                st.write(f"**Risk Probability:** {prob:.1f}%")
            
            st.info(f"Calculated BMI: {bmi:.2f}")
                
        except Exception as e:
            st.error(f"Prediction Error: {e}")

# 5. TECHNICAL DEBUG
with st.expander("Show Scaler Debugging"):
    st.write("Feature Order Sent:", ['gender', 'ap_hi', 'ap_lo', 'chol', 'gluc', 'smoke', 'alco', 'active', 'age_yrs', 'bmi'])
    st.write("Raw Values:", input_data if 'input_data' in locals() else "No data yet")