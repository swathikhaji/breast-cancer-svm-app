import streamlit as st
import numpy as np
import pickle
import os

# Configure page config
st.set_page_config(
    page_title="Breast Cancer Detection Classifier App",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Title and Description
st.title("Breast Cancer Diagnostic Classifier App")
st.markdown("""
This application is a user-friendly diagnostic classification interface
reproducing and extending the research of Abien Fred Agarap (2018).
Input the 30 standardized or unscaled numerical tumor parameters below to obtain
a malignancy prediction from our optimized Support Vector Machine.
""")

# Sidebar Disclaimer
st.sidebar.warning("""
**Medical Disclaimer:**
This web application is created for academic and research demonstration purposes only.
It is **not** a clinical diagnostic tool and should not be used in medical decision-making.
""")

# Load tuned SVM model & fold-specific Scaler
@st.cache_resource
def load_assets():
    scaler_path = "scaler_tuned.pkl"
    model_path = "svm_tuned.pkl"
    if not os.path.exists(scaler_path) or not os.path.exists(model_path):
        return None, None
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return scaler, model

scaler, model = load_assets()

if model is None or scaler is None:
    st.error("Model artifacts could not be loaded. Please ensure 'scaler_tuned.pkl' and 'svm_tuned.pkl' are in the application directory.")
else:
    st.success("Optimized L2-SVM Classification engine initialized.")

    # Default standard input sample (True Malignant instance from Wisconsin dataset)
    malignant_sample = [
        17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
        1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
        25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189
    ]

    # 30 Input Fields split logically
    st.subheader("Input Diagnostic Parameters")
    features = []

    col1, col2 = st.columns(2)
    for i in range(30):
        if i < 15:
            with col1:
                val = st.number_input(f"Feature {i} (Default):", value=float(malignant_sample[i]), format="%.6f")
                features.append(val)
        else:
            with col2:
                val = st.number_input(f"Feature {i} (Default):", value=float(malignant_sample[i]), format="%.6f")
                features.append(val)

    if st.button("Run Classifier Prediction", type="primary"):
        input_arr = np.array(features).reshape(1, -1)
        # Apply preprocessing scaling exactly
        scaled_input = scaler.transform(input_arr)
        prediction = model.predict(scaled_input)[0]

        st.subheader("Diagnostic Score")
        if prediction == 0:
            st.error("Classifier Result: MALIGNANT")
        else:
            st.success("Classifier Result: BENIGN")

        st.info("Classification is executed via the tuned L2-SVM kernel.")