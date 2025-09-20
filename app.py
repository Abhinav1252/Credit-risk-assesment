import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load saved pipeline
pipeline = joblib.load("credit_risk_model.pkl")
model = pipeline.named_steps['classifier']   # Extract model for SHAP
preprocessor = pipeline.named_steps['preprocessor']

st.title("📊 Credit Risk Prediction App")
st.write("Enter applicant details to predict credit approval category (P1–P4).")

# --- Input fields (modify based on your features) ---
age = st.number_input("Age of Oldest TL", min_value=18, max_value=100, step=1)
marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Widowed"])
education = st.selectbox("Education Level", [1, 2, 3, 4])  
gender = st.selectbox("Gender", ["Male", "Female"])
last_prod = st.selectbox("Last Product Enquiry", ["PL", "CC", "HL", "CL"])  
first_prod = st.selectbox("First Product Enquiry", ["PL", "CC", "HL", "CL"])  

# --- Prediction Button ---
if st.button("Predict"):
    input_data = pd.DataFrame([{
        "Age_Oldest_TL": age,
        "MARITALSTATUS": marital,
        "EDUCATION": education,
        "GENDER": gender,
        "last_prod_enq2": last_prod,
        "first_prod_enq2": first_prod
    }])

    # Predict class
    pred = pipeline.predict(input_data)[0]
    st.success(f"✅ Predicted Approval Category: **{pred}**")

    # --- SHAP Explainability ---
    st.subheader("🔎 Feature Contribution (SHAP)")
    explainer = shap.TreeExplainer(model)
    X_transformed = preprocessor.transform(input_data)
    shap_values = explainer.shap_values(X_transformed)

    shap.summary_plot(shap_values, X_transformed, feature_names=preprocessor.get_feature_names_out(), show=False)
    st.pyplot(plt.gcf())


