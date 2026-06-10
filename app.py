import streamlit as st
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Page configuration
st.set_page_config(
    page_title="Hypertension Risk Predictor",
    page_icon="🫀",
    layout="wide"
)

# Title and description
st.title("🫀 Hypertension Risk Prediction System")
st.markdown("""
This tool predicts the risk of elevated systolic blood pressure (SBP ≥ 120 mmHg) 
using clinical patient data.
""")

# Load models
@st.cache_resource
def load_models():
    log_reg = joblib.load('logistic_regression_model.pkl')
    svm = joblib.load('svm_model.pkl')
    xgb = joblib.load('xgboost_model.pkl')
    feature_names = joblib.load('feature_names.pkl')
    return log_reg, svm, xgb, feature_names

try:
    log_reg, svm, xgb, feature_names = load_models()
except FileNotFoundError:
    st.error("Model files not found! Please ensure all .pkl files are in the same directory.")
    st.stop()

# Sidebar for model selection
st.sidebar.header("⚙️ Configuration")
selected_model = st.sidebar.selectbox(
    "Select Model",
    ["Logistic Regression", "SVM", "XGBoost", "Ensemble (All Models)"]
)

st.sidebar.markdown("---")
st.sidebar.info("""
**Model Performance:**
- Logistic Regression: AUC = 0.771
- SVM: AUC = 0.773  
- XGBoost: AUC = 0.785
""")

# Main input form
st.header("📋 Patient Information")

col1, col2 = st.columns(2)

with col1:
    dbp = st.number_input("Diastolic Blood Pressure (DBP) mmHg", 
                          min_value=40, max_value=150, value=80)
    bmi = st.number_input("BMI (kg/m²)", 
                          min_value=10.0, max_value=60.0, value=25.0, step=0.1)
    age = st.number_input("Age (years)", 
                          min_value=18, max_value=100, value=40)
    married = st.selectbox("Marital Status", ["Not Married", "Married"])
    male_gender = st.selectbox("Gender", ["Female", "Male"])
    hgb_centered = st.number_input("Hemoglobin (centered)", 
                                   value=0.0, step=0.1)

with col2:
    adv_hiv = st.selectbox("Advanced HIV", ["No", "Yes"])
    survtime = st.number_input("Survival/Follow-up Time", 
                               min_value=0, max_value=5000, value=500)
    event = st.selectbox("Event Occurred", ["No", "Yes"])
    arv_naive = st.selectbox("ARV Naive", ["No", "Yes"])
    urban_clinic = st.selectbox("Clinic Location", ["Rural", "Urban"])
    log_creat_centered = st.number_input("Log Creatinine (centered)", 
                                         value=0.0, step=0.1)

# Convert categorical inputs to binary
married_bin = 1 if married == "Married" else 0
male_gender_bin = 1 if male_gender == "Male" else 0
adv_hiv_bin = 1 if adv_hiv == "Yes" else 0
event_bin = 1 if event == "Yes" else 0
arv_naive_bin = 1 if arv_naive == "Yes" else 0
urban_clinic_bin = 1 if urban_clinic == "Urban" else 0

# Create feature dictionary
patient_data = {
    'DBP': dbp,
    'BMI': np.log1p(bmi),  # Apply log transformation
    'age': np.log1p(age),  # Apply log transformation
    'married': married_bin,
    'male.gender': male_gender_bin,
    'hgb_centered': hgb_centered,
    'adv_HIV': adv_hiv_bin,
    'survtime': np.log1p(survtime),  # Apply log transformation
    'event': event_bin,
    'arv_naive': arv_naive_bin,
    'urban.clinic': urban_clinic_bin,
    'log_creat_centered': log_creat_centered
}

# Create DataFrame
input_df = pd.DataFrame([patient_data])

# Display input summary
st.markdown("---")
st.subheader("📊 Input Summary")
st.write(input_df)

# Prediction button
if st.button("🔮 Predict Hypertension Risk", type="primary"):
    
    st.markdown("---")
    st.subheader(" Prediction Results")
    
       # Make predictions based on selected model
    if selected_model == "Logistic Regression":
        proba = log_reg.predict_proba(input_df)[0, 1]
        prediction = 1 if proba >= 0.5 else 0
        model_used = "Logistic Regression"
        
    elif selected_model == "SVM":
        proba = svm.predict_proba(input_df)[0, 1]
        prediction = 1 if proba >= 0.5 else 0
        model_used = "Support Vector Machine"
        
    elif selected_model == "XGBoost":
        proba = xgb.predict_proba(input_df)[0, 1]
        prediction = 1 if proba >= 0.5 else 0
        model_used = "XGBoost"
        
    else:  # Ensemble
        proba_lr = log_reg.predict_proba(input_df)[0, 1]
        proba_svm = svm.predict_proba(input_df)[0, 1]
        proba_xgb = xgb.predict_proba(input_df)[0, 1]
        
        # Average probabilities
        proba = (proba_lr + proba_svm + proba_xgb) / 3
        prediction = 1 if proba >= 0.5 else 0
        model_used = "Ensemble (Average of all models)"
    
    # Display results
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Risk Probability", f"{proba:.2%}")
    
    with col2:
        # FIXED: Removed [0] because prediction is now a single number
        risk_level = "HIGH" if prediction == 1 else "LOW"
        st.metric("Risk Category", risk_level)
    
    with col3:
        st.metric("Model Used", model_used.split()[0])
    
    # Visual indicator
    if prediction == 1:
        st.error(f"⚠️ **HIGH RISK**: This patient has a {proba:.1%} probability of elevated SBP (≥120 mmHg)")
        st.warning("""
        **Recommendations:**
        - Immediate blood pressure monitoring
        - Lifestyle modification counseling
        - Consider clinical intervention
        - Follow-up within 1-2 weeks
        """)
    else:
        st.success(f"✅ **LOW RISK**: This patient has a {proba:.1%} probability of elevated SBP")
        st.info("""
        **Recommendations:**
        - Routine monitoring
        - Maintain healthy lifestyle
        - Annual check-ups recommended
        """)
    
    # Show individual model predictions for ensemble
    if selected_model == "Ensemble (All Models)":
        st.markdown("---")
        st.subheader("📊 Individual Model Predictions")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Logistic Regression", f"{proba_lr:.2%}")
        
        with col2:
            st.metric("SVM", f"{proba_svm:.2%}")
        
        with col3:
            st.metric("XGBoost", f"{proba_xgb:.2%}")
            # Footer
st.markdown("---")
st.markdown("""
<style>
.footer {
    position: fixed;
    left: 0;
    bottom: 0;
    width: 100%;
    background-color: #f1f1f1;
    color: #666;
    text-align: center;
    padding: 10px;
}
</style>
<div class='footer'>
Hypertension Prediction System | For Clinical Decision Support Only
</div>
""", unsafe_allow_html=True)
