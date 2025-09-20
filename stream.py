import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder

# --------- UI Styling ----------
st.set_page_config(page_title="Credit Risk Dashboard", layout="wide")
st.markdown("""
    <style>
    .main {background: linear-gradient(90deg, #1f4037 0%, #99f2c8 100%) !important;}
    .stButton>button {color: white; background: #2b5876;}
    </style>
    """, unsafe_allow_html=True)
st.markdown("<h1 style='color:#2b5876;'>💳 Credit Risk Scoring App</h1>", unsafe_allow_html=True)

st.sidebar.header("1. Upload Customer Data")
uploaded = st.sidebar.file_uploader("Upload .csv file", type=["csv"])

# --------- Model Load -----------
# Replace with your actual model file saved with joblib
# model = joblib.load("credit_model.joblib")
# For demo, we'll simulate a model
from sklearn.ensemble import RandomForestClassifier
def get_demo_model(X):
    rf = RandomForestClassifier()
    rf.fit(np.random.rand(30, X.shape[1]), np.random.choice(['P1', 'P2', 'P3', 'P4'], 30))
    return rf

# --------- Main App Logic ----------
if uploaded:
    df = pd.read_csv(uploaded)
    X = df.copy()

    # --- PREPROCESSING PLACEHOLDER ---
    # Insert your preprocessing & feature engineering logic here
    # Example: df['EDUCATION'] = df['EDUCATION'].map(mapping).fillna(1)
    # Align columns if needed

    # model = joblib.load("credit_model.joblib")
    model = get_demo_model(X)
    prediction = model.predict(X)
    df['Risk_Segment'] = prediction

    st.markdown("## 📊 Prediction Results")
    st.dataframe(df.head(20).style.applymap(
        lambda x: 'background-color: #f44336; color:white;' if x == 'P4'
        else ('background-color: #ff9800; color:black;' if x == 'P3'
              else ('background-color: #ffeb3b; color:black;' if x == 'P2'
                    else ('background-color: #4caf50; color:white;' if x == 'P1' else '')))
    , subset=['Risk_Segment']))

    st.markdown("## 🎨 Feature Distribution")
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if num_cols:
        selected = st.selectbox("Choose numeric feature", num_cols)
        fig, ax = plt.subplots()
        sns.kdeplot(df[selected], fill=True, color='#2b5876', ax=ax)
        st.pyplot(fig)

    st.markdown("## 🥧 Risk Segment Share")
    seg_counts = df['Risk_Segment'].value_counts()
    color_map = {'P1':'#4caf50', 'P2':'#ffeb3b', 'P3':'#ff9800', 'P4':'#f44336'}
    fig2, ax2 = plt.subplots()
    ax2.pie(seg_counts, labels=seg_counts.index,
            colors=[color_map[k] for k in seg_counts.index],
            autopct='%1.1f%%', startangle=140,
            wedgeprops={'edgecolor':'white', 'linewidth':1.5})
    ax2.axis("equal")
    st.pyplot(fig2)

    st.sidebar.markdown("### 2. Download Results")
    csv_out = df.to_csv(index=False).encode()
    st.sidebar.download_button("Download results (.csv)", csv_out, "credit_risk_predictions.csv")

    st.sidebar.markdown("---")
    st.sidebar.info("Built with ❤️ by [Your Name] | Powered by Streamlit")

else:
    st.info("Upload a CSV file with required features for prediction and analytics.")
