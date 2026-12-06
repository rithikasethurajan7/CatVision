import streamlit as st
import numpy as np
from PIL import Image

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="CatVision AI",
    page_icon="🐱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: #F7F6FC;
}

header {
    background: transparent !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #292344;
}

.subtitle {
    font-size: 16px;
    color: #77738C;
    margin-bottom: 25px;
}

.info-card {
    background: white;
    padding: 23px;
    border-radius: 18px;
    border: 1px solid #ECE9F5;
    box-shadow: 0 4px 15px rgba(40,30,80,0.04);
    min-height: 115px;
}

.card-title {
    color: #858096;
    font-size: 14px;
}

.card-value {
    color: #30294A;
    font-size: 25px;
    font-weight: 750;
    margin-top: 8px;
}

.result-card {
    background: white;
    padding: 28px;
    border-radius: 20px;
    border: 1px solid #E9E5F3;
    text-align: center;
}

.result-label {
    font-size: 15px;
    color: #77738C;
}

.result-value {
    font-size: 34px;
    font-weight: 800;
    color: #7156C9;
    margin: 12px;
}

div.stButton > button {
    background: #7961CC;
    color: white;
    border: none;
    border-radius: 12px;
    height: 48px;
    font-weight: 650;
    width: 100%;
}

div.stButton > button:hover {
    background: #6248B5;
    color: white;
    border: none;
}

section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #EEEAF6;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2 {
    color: #33294F;
}

hr {
    border-color: #EAE6F2;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    data = np.load("cat_model.npz")

    W = data["W"]
    b = float(data["b"])

    return W, b


def sigmoid(z):

    z = np.clip(z, -500, 500)

    return 1 / (1 + np.exp(-z))


# ---------------- PREDICTION ----------------

def predict_image(image, W, b):

    image = image.convert("RGB")

    image = image.resize((64, 64))

    image_array = np.array(image)

    image_array = image_array.reshape(-1, 1) / 255.0

    probability = sigmoid(
        np.dot(W.T, image_array) + b
    )[0, 0]

    if probability >= 0.5:

        result = "CAT"

        confidence = probability * 100

    else:

        result = "NON-CAT"

        confidence = (1 - probability) * 100

    return result, confidence, probability * 100


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("# 🐱 CatVision AI")

    st.caption("Image Classification System")

    st.markdown("---")

    st.markdown("### Navigation")

    st.markdown("🏠  Dashboard")

    st.markdown("🖼️  Image Prediction")

    st.markdown("📊  Model Information")

    st.markdown("---")

    st.markdown("### Model Details")

    st.write("**Algorithm:** Logistic Regression")

    st.write("**Learning:** Gradient Descent")

    st.write("**Framework:** NumPy")

    st.write("**Image Size:** 64 × 64")

    st.write("**Classes:** Cat / Non-Cat")

    st.markdown("---")

    st.caption("Built using Coursera Deep Learning concepts")


# ---------------- MAIN HEADER ----------------

st.markdown(
    '<div class="main-title">CatVision AI 🐱</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Cat and Non-Cat Image Classification'
    '</div>',
    unsafe_allow_html=True
)


# ---------------- DASHBOARD CARDS ----------------

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="info-card">
        <div class="card-title">MODEL TYPE</div>
        <div class="card-value">Logistic Regression</div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="info-card">
        <div class="card-title">IMAGE INPUT</div>
        <div class="card-value">64 × 64 Pixels</div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown("""
    <div class="info-card">
        <div class="card-title">CLASSIFICATION</div>
        <div class="card-value">Binary Class</div>
    </div>
    """, unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)

# ---------------- IMAGE UPLOAD SECTION ----------------

st.markdown("## 🖼️ Image Prediction")

st.write(
    "Upload an image below to find out whether it contains a cat."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG or PNG image."
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns([1, 1], gap="large")

    with left:

        st.markdown("### Uploaded Image")

        st.image(
            image,
            caption="Your selected image",
            width="stretch"
        )

    with right:

        st.markdown("### Prediction Result")

        if st.button("✨ Analyze Image", use_container_width=True):

            try:

                W, b = load_model()

                if image.width == 0 or image.height == 0:
                    st.error("Invalid image.")
                    st.stop()

                if W.shape[0] != 64 * 64 * 3:
                    st.error("Model input size does not match.")
                    st.stop()

                result, confidence, cat_probability = predict_image(
                    image, W, b
                )

                st.session_state["result"] = result
                st.session_state["confidence"] = confidence
                st.session_state["cat_probability"] = cat_probability

            except FileNotFoundError:

                st.error(
                    "Trained model not found. Run python model.py first."
                )

            except Exception as error:

                st.error(f"Prediction failed: {error}")


    # ---------------- DISPLAY RESULT ----------------

    if "result" in st.session_state:

        st.markdown("---")

        result = st.session_state["result"]

        confidence = st.session_state["confidence"]

        cat_probability = st.session_state["cat_probability"]

        st.markdown("## 🎯 Analysis Result")

        result_col, probability_col = st.columns(2)

        with result_col:

            if result == "CAT":

                st.success("🐱 CAT DETECTED")

            else:

                st.info("NON-CAT DETECTED")

            st.markdown(
                f'<div class="result-card">'
                f'<div class="result-label">Predicted Class</div>'
                f'<div class="result-value">{result}</div>'
                f'<div class="result-label">'
                f'Prediction confidence: {confidence:.2f}%'
                f'</div></div>',
                unsafe_allow_html=True
            )

        with probability_col:

            st.markdown("### Cat Probability")

            st.metric(
                "Probability of Cat",
                f"{cat_probability:.2f}%"
            )

            st.progress(
                min(max(cat_probability / 100, 0.0), 1.0)
            )

            st.caption(
                "The value represents the model's estimated "
                "probability for the cat class."
            )

        st.markdown("---")

        st.caption(
            "Note: Confidence is the model's estimated probability, "
            "not a guarantee of prediction correctness."
        )

else:

    st.info(
        "👆 Upload an image to start your first prediction."
    )


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    "<center style='color:#89849B;'>"
    "CatVision AI | Built with Python, NumPy and Streamlit"
    "<br>Based on Deep Learning Specialization – Weeks 1 & 2"
    "</center>",
    unsafe_allow_html=True
)
