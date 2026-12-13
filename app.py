import os
import pickle

import numpy as np
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="BreastCare AI | Research Demo",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------
# CUSTOM WEBSITE DESIGN
# --------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    .stApp {
        background: linear-gradient(180deg, #f0faf7 0%, #f8fbff 45%, #ffffff 100%);
        font-family: 'DM Sans', sans-serif;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: #153c38 !important;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        background: linear-gradient(135deg, #103f3b 0%, #167c70 65%, #28a891 100%);
        padding: 38px;
        border-radius: 24px;
        color: white;
        margin-bottom: 26px;
        box-shadow: 0 12px 35px rgba(19, 91, 79, 0.16);
    }

    .hero h1 {
        color: white !important;
        font-size: clamp(2rem, 4vw, 3.2rem);
        line-height: 1.15;
        margin-bottom: 12px;
    }

    .hero p {
        color: #e1f6ef;
        font-size: 1.05rem;
        max-width: 720px;
        line-height: 1.8;
    }

    .eyebrow {
        color: #a9f1df;
        font-size: 0.8rem;
        letter-spacing: 2px;
        font-weight: 700;
        text-transform: uppercase;
    }

    .section-card {
        background: white;
        border: 1px solid #e0eee9;
        border-radius: 18px;
        padding: 24px;
        margin-bottom: 18px;
        box-shadow: 0 5px 20px rgba(28, 72, 64, 0.045);
    }

    .section-card h3 {
        margin-top: 0;
    }

    .small-muted {
        color: #647b79;
        font-size: 0.94rem;
        line-height: 1.7;
    }

    div.stButton > button {
        border-radius: 12px;
        min-height: 48px;
        font-weight: 700;
        border: 1px solid #c9e4dc;
        transition: all 0.2s ease;
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #167c70, #20a58d);
        color: white;
        border: none;
    }

    div.stButton > button:hover {
        border-color: #167c70;
        transform: translateY(-1px);
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e0eee9;
        padding: 18px;
        border-radius: 16px;
    }

    div[data-testid="stExpander"] {
        background: white;
        border: 1px solid #e0eee9;
        border-radius: 14px;
    }

    .footer {
        text-align: center;
        color: #718581;
        padding: 24px 0 8px;
        font-size: 0.85rem;
    }

    [data-testid="stSidebar"] {
        background: #eff8f5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# MODEL FILES
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "svm_tuned.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler_tuned.pkl")


@st.cache_resource
def load_assets():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    return model, scaler


# --------------------------------------------------
# FEATURE NAMES
# WDBC feature order: mean, error, worst
# --------------------------------------------------
FEATURE_NAMES = [
    "Mean radius",
    "Mean texture",
    "Mean perimeter",
    "Mean area",
    "Mean smoothness",
    "Mean compactness",
    "Mean concavity",
    "Mean concave points",
    "Mean symmetry",
    "Mean fractal dimension",

    "Radius error",
    "Texture error",
    "Perimeter error",
    "Area error",
    "Smoothness error",
    "Compactness error",
    "Concavity error",
    "Concave points error",
    "Symmetry error",
    "Fractal dimension error",

    "Worst radius",
    "Worst texture",
    "Worst perimeter",
    "Worst area",
    "Worst smoothness",
    "Worst compactness",
    "Worst concavity",
    "Worst concave points",
    "Worst symmetry",
    "Worst fractal dimension",
]

# Example record from the Wisconsin Diagnostic Breast Cancer dataset.
# This is an example for demonstrating the interface, not patient data.
SAMPLE_VALUES = [
    17.99, 10.38, 122.8, 1001.0, 0.1184,
    0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
    1.095, 0.9053, 8.589, 153.4, 0.006399,
    0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
    25.38, 17.33, 184.6, 2019.0, 0.1622,
    0.6656, 0.7119, 0.2654, 0.4601, 0.1189,
]


# --------------------------------------------------
# PREDICTION HELPERS
# --------------------------------------------------
def predict_record(model, scaler, values):
    input_array = np.asarray(values, dtype=float).reshape(1, -1)

    if input_array.shape[1] != 30:
        raise ValueError("Exactly 30 measurements are required.")

    if not np.isfinite(input_array).all():
        raise ValueError("All measurements must be finite numbers.")

    scaled_input = scaler.transform(input_array)
    prediction = model.predict(scaled_input)[0]

    # Use the saved model's actual class labels.
    # The standard sklearn WDBC encoding is 0 = malignant, 1 = benign.
    classes = list(getattr(model, "classes_", []))

    if classes == [0, 1] or classes == [0.0, 1.0]:
        if prediction == 0:
            return "MALIGNANT"
        if prediction == 1:
            return "BENIGN"

    # Some models store the original labels directly.
    label = str(prediction).strip().lower()

    if label in {"m", "malignant"}:
        return "MALIGNANT"

    if label in {"b", "benign"}:
        return "BENIGN"

    raise ValueError(
        "The model's class labels could not be mapped safely. "
        "Please check the original training label encoding."
    )


def show_prediction(result):
    st.markdown("---")
    st.subheader("Prediction result")

    if result == "BENIGN":
        st.success(
            "## BENIGN — model prediction\n\n"
            "The model classified this measurement record as benign. "
            "This is a model output, not confirmation that a person "
            "does not have cancer."
        )
    elif result == "MALIGNANT":
        st.error(
            "## MALIGNANT — model prediction\n\n"
            "The model classified this measurement record as malignant. "
            "This is not a confirmed diagnosis. Please consult a qualified "
            "healthcare professional for medical evaluation."
        )


# --------------------------------------------------
# HERO HEADER
# --------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Machine Learning · Research Project</div>
        <h1>🩺 BreastCare AI</h1>
        <p>
            Explore a Support Vector Machine (SVM) research model for
            classifying breast tumour measurements. Try the sample demo
            or open the advanced section to enter all 30 measurements.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.markdown("## 🩺 BreastCare AI")
    st.caption("Research demonstration")
    st.markdown("---")
    st.markdown("### About this project")
    st.write(
        "This interface demonstrates a trained Support Vector Machine "
        "classifier using measurements from the Wisconsin Diagnostic "
        "Breast Cancer dataset."
    )
    st.markdown("---")
    st.warning(
        "Not a medical device. Never use this website to diagnose, "
        "rule out cancer, or choose a treatment."
    )


# --------------------------------------------------
# INTRODUCTION
# --------------------------------------------------
st.markdown(
    """
    <div class="section-card">
        <h3>Welcome to your research dashboard</h3>
        <p class="small-muted">
            You do not need to understand all 30 measurements to try the
            demonstration. Use the sample button below to see the model
            working. If you have a complete dataset record, you can enter
            the measurements in Advanced Mode.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.markdown("### 🧪 Sample demonstration")
    st.write(
        "Run the existing model on a sample measurement record. "
        "The record is included only to demonstrate the software."
    )

    if st.button(
        "▶  Run sample prediction",
        type="primary",
        use_container_width=True,
    ):
        try:
            model, scaler = load_assets()
            sample_result = predict_record(model, scaler, SAMPLE_VALUES)
            st.session_state["sample_result"] = sample_result
            st.session_state.pop("advanced_result", None)
        except Exception as exc:
            st.error(f"Could not run the sample prediction: {exc}")

with right:
    st.markdown(
        """
        <div class="section-card">
            <h3>💡 Understanding the result</h3>
            <p><b>Benign</b></p>
            <p class="small-muted">
                The model's non-malignant class. This is not a guarantee
                that a tumour or health concern is harmless.
            </p>
            <hr>
            <p><b>Malignant</b></p>
            <p class="small-muted">
                The model's malignant class. A healthcare professional
                must interpret any real medical findings.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

if "sample_result" in st.session_state:
    show_prediction(st.session_state["sample_result"])


# --------------------------------------------------
# ADVANCED INPUTS
# --------------------------------------------------
st.markdown("---")
st.markdown("## Advanced Mode")
st.write(
    "Use this section only if you have all 30 measurements in the "
    "correct order and units. The initial values are example data, "
    "not values for a real patient."
)

with st.expander("Open all 30 measurement inputs", expanded=False):
    st.info(
        "The model expects the original 30 Wisconsin dataset features. "
        "Changing or omitting features would require a different trained model."
    )

    input_values = []

    groups = [
        ("Group 1 · Mean measurements", 0, 10),
        ("Group 2 · Standard error measurements", 10, 20),
        ("Group 3 · Worst measurements", 20, 30),
    ]

    for group_title, start, end in groups:
        st.markdown(f"### {group_title}")

        cols = st.columns(2)

        for index in range(start, end):
            with cols[(index - start) % 2]:
                value = st.number_input(
                    FEATURE_NAMES[index],
                    value=float(SAMPLE_VALUES[index]),
                    format="%.6f",
                    key=f"feature_{index}",
                    help=(
                        "Example value only. Replace it with a measurement "
                        "from a compatible dataset record."
                    ),
                )
                input_values.append((index, value))

    if st.button(
        "Run prediction on entered measurements",
        type="primary",
        use_container_width=True,
    ):
        try:
            ordered_values = [
                value for index, value in sorted(input_values)
            ]
            model, scaler = load_assets()
            advanced_result = predict_record(
                model, scaler, ordered_values
            )
            st.session_state["advanced_result"] = advanced_result
            st.session_state.pop("sample_result", None)
        except Exception as exc:
            st.error(f"Could not run the prediction: {exc}")

if "advanced_result" in st.session_state:
    show_prediction(st.session_state["advanced_result"])


# --------------------------------------------------
# FOOTER AND DISCLAIMER
# --------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div class="section-card">
        <h3>⚕️ Important medical disclaimer</h3>
        <p class="small-muted">
            BreastCare AI is an academic machine-learning demonstration.
            It has not been established as a clinically validated diagnostic
            tool. Predictions may be wrong and must not be used for medical
            decisions. Real symptoms, screening results, or concerns should
            be discussed with a qualified healthcare professional.
        </p>
        <p class="small-muted">
            Sample inputs are for software demonstration only and do not
            represent an assessment of the website visitor.
        </p>
    </div>
    <div class="footer">
        BreastCare AI · Academic Research Demonstration · SVM Classifier
    </div>
    """,
    unsafe_allow_html=True,
)
