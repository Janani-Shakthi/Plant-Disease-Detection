from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from keras.models import load_model


# -------------------------------------------------------------------
# PlantCare AI — Streamlit interface for the existing 3-class CNN.
# The model architecture and class order are intentionally unchanged.
# -------------------------------------------------------------------

st.set_page_config(
    page_title="PlantCare AI | Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "dataset" / "disease.h5"
IMAGE_SIZE = (256, 256)

# Keep this order aligned with the labels used when the CNN was trained.
CLASS_NAMES = [
    "Corn-Common_rust",
    "Potato-Early_blight",
    "Tomato-Bacterial_spot",
]

DISEASE_DETAILS = {
    "Corn-Common_rust": {
        "plant": "Corn",
        "disease": "Common rust",
        "summary": "A fungal disease commonly associated with reddish-brown pustules on corn leaves.",
        "look_for": "Small, raised rust-coloured spots or pustules, often scattered across the leaf surface.",
    },
    "Potato-Early_blight": {
        "plant": "Potato",
        "disease": "Early blight",
        "summary": "A fungal disease that can cause brown leaf spots, often with a target-like ring pattern.",
        "look_for": "Brown to dark spots, sometimes with concentric rings and yellowing around affected tissue.",
    },
    "Tomato-Bacterial_spot": {
        "plant": "Tomato",
        "disease": "Bacterial spot",
        "summary": "A bacterial disease that may produce small, dark, water-soaked-looking lesions on leaves.",
        "look_for": "Small dark spots that may become irregular; symptoms can also appear on stems and fruit.",
    },
}


# -------------------------------------------------------------------
# Styling
# -------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --pc-forest: #173f35;
        --pc-green: #2f7658;
        --pc-mint: #e9f3ec;
        --pc-cream: #f7f8f3;
        --pc-ink: #20332b;
        --pc-muted: #6e7d73;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--pc-ink);
    }

    .stApp {
        background:
            radial-gradient(circle at 92% 4%, rgba(215, 234, 218, .55), transparent 25rem),
            var(--pc-cream);
    }

    [data-testid="stHeader"] { background: rgba(247, 248, 243, .86); }
    [data-testid="stSidebar"] {
        background: #edf4ed;
        border-right: 1px solid #dce8dd;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--pc-forest) !important;
        letter-spacing: -0.035em;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: .65rem;
        color: var(--pc-forest);
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 1.15rem;
        letter-spacing: -.03em;
        margin-bottom: 1.8rem;
    }

    .brand-mark {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 2.2rem;
        height: 2.2rem;
        border-radius: .8rem;
        background: #dcecdf;
        font-size: 1.15rem;
    }

    .eyebrow {
        color: var(--pc-green);
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: .6rem;
    }

    .hero-title {
        color: var(--pc-forest);
        font-family: 'Manrope', sans-serif;
        font-size: clamp(2.1rem, 5vw, 3.65rem);
        line-height: 1.08;
        font-weight: 800;
        letter-spacing: -.055em;
        margin: 0 0 .85rem 0;
    }

    .hero-copy {
        color: var(--pc-muted);
        font-size: 1.04rem;
        line-height: 1.75;
        max-width: 42rem;
        margin-bottom: 1.35rem;
    }

    .hero-panel {
        background: linear-gradient(135deg, #e5f0e5 0%, #f3f6ed 100%);
        border: 1px solid #d9e8d9;
        border-radius: 1.5rem;
        padding: 1.55rem;
        min-height: 15rem;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .hero-leaf {
        font-size: 4.2rem;
        line-height: 1;
        margin-bottom: .8rem;
    }

    .hero-panel-title {
        color: var(--pc-forest);
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 1.15rem;
        margin-bottom: .4rem;
    }

    .hero-panel-copy {
        color: #607468;
        font-size: .9rem;
        line-height: 1.6;
    }

    .section-kicker {
        color: var(--pc-green);
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin: 1.7rem 0 .35rem 0;
    }

    .section-copy {
        color: var(--pc-muted);
        margin: 0 0 1rem 0;
        line-height: 1.6;
    }

    div[data-testid="stFileUploader"] {
        background: #ffffff;
        border: 1.5px dashed #a9c5ae;
        border-radius: 1.1rem;
        padding: .8rem;
    }

    div[data-testid="stFileUploader"] section {
        background: transparent;
    }

    .stButton > button {
        background: var(--pc-forest);
        color: white;
        border: 1px solid var(--pc-forest);
        border-radius: .8rem;
        min-height: 2.9rem;
        padding: .55rem 1.35rem;
        font-weight: 700;
        transition: all .18s ease;
    }

    .stButton > button:hover {
        background: var(--pc-green);
        border-color: var(--pc-green);
        color: white;
        transform: translateY(-1px);
    }

    .info-card {
        background: white;
        border: 1px solid #e3eae2;
        border-radius: 1.05rem;
        padding: 1.15rem 1.2rem;
        height: 100%;
        box-shadow: 0 5px 18px rgba(34, 68, 48, .035);
    }

    .info-card-label {
        color: var(--pc-muted);
        font-size: .78rem;
        margin-bottom: .4rem;
    }

    .info-card-value {
        color: var(--pc-forest);
        font-family: 'Manrope', sans-serif;
        font-size: 1.12rem;
        font-weight: 800;
    }

    .result-panel {
        background: linear-gradient(135deg, #e6f2e8 0%, #f6f8f1 100%);
        border: 1px solid #d2e5d5;
        border-radius: 1.2rem;
        padding: 1.4rem;
        margin-top: .8rem;
    }

    .result-label {
        color: var(--pc-green);
        font-size: .75rem;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
    }

    .result-name {
        color: var(--pc-forest);
        font-family: 'Manrope', sans-serif;
        font-size: 1.8rem;
        font-weight: 800;
        letter-spacing: -.04em;
        margin: .35rem 0;
    }

    .result-description {
        color: #617568;
        line-height: 1.65;
    }

    .fine-print {
        color: #7a887e;
        font-size: .78rem;
        line-height: 1.55;
    }

    hr {
        border-color: #e2e9e0 !important;
        margin: 1.6rem 0 !important;
    }

    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------
# Model loading
# -------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file was not found at: {MODEL_PATH}. "
            "Please make sure dataset/disease.h5 is included."
        )
    return load_model(str(MODEL_PATH))


# -------------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="brand-mark">🌿</span> PlantCare AI</div>',
        unsafe_allow_html=True,
    )
    st.markdown("### Your plant health companion")
    st.caption("An image-based demonstration powered by the project's existing CNN model.")
    st.markdown("---")
    st.markdown("**Currently supported plants**")
    st.markdown("- 🌽 Corn")
    st.markdown("- 🥔 Potato")
    st.markdown("- 🍅 Tomato")
    st.markdown("---")
    st.markdown("**How it works**")
    st.caption(
        "Upload a clear leaf photo. PlantCare AI resizes the image and sends it "
        "to the trained model to estimate one of its three supported classes."
    )
    st.markdown("---")
    st.caption("PlantCare AI · Educational prototype")


# -------------------------------------------------------------------
# Main page
# -------------------------------------------------------------------

st.markdown(
    '<div class="eyebrow">SMARTER INSIGHTS FOR HEALTHIER PLANTS</div>'
    '<div class="hero-title">A healthier harvest<br>starts with a closer look.</div>'
    '<div class="hero-copy">Upload a photo of a plant leaf and let PlantCare AI '
    'check it against the three disease categories supported by this research model.</div>',
    unsafe_allow_html=True,
)

hero_left, hero_right = st.columns([1.65, 1], gap="large")
with hero_left:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-label">IMAGE-BASED SCREENING</div>
            <div class="info-card-value">From leaf photo to model prediction</div>
            <p class="section-copy" style="margin-top:.55rem;margin-bottom:0">
                Designed for a simple first look at corn, potato and tomato leaf images.
                Use a well-lit photo with the leaf clearly in frame.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hero_right:
    st.markdown(
        """
        <div class="hero-panel">
            <div class="hero-leaf">🌱</div>
            <div class="hero-panel-title">Grow with more insight</div>
            <div class="hero-panel-copy">A simple AI-assisted starting point for exploring visible leaf symptoms.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-kicker">01 / Start a check</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-copy">Choose a JPG, JPEG or PNG image. '
    'For best results, use a sharp, well-lit photo of one leaf.</div>',
    unsafe_allow_html=True,
)

upload_col, preview_col = st.columns([1, 1], gap="large")

with upload_col:
    uploaded_file = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG.",
        label_visibility="collapsed",
    )
    st.markdown(
        '<p class="fine-print">Your image is processed by the local application '
        'and is not used to retrain the model.</p>',
        unsafe_allow_html=True,
    )

image_bgr = None
if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        st.error("We couldn't read that image. Please choose a valid JPG or PNG file.")
        uploaded_file = None

with preview_col:
    if uploaded_file is not None and image_bgr is not None:
        preview_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        st.image(preview_rgb, caption="Your uploaded leaf image", use_container_width=True)
    else:
        st.markdown(
            """
            <div class="info-card" style="min-height:12rem;display:flex;justify-content:center;align-items:center;text-align:center">
                <div>
                    <div style="font-size:2.5rem">🍃</div>
                    <div class="info-card-value">Your image preview</div>
                    <div class="fine-print">Your selected leaf photo will appear here.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

predict_col, _ = st.columns([1, 2])
with predict_col:
    predict_clicked = st.button(
        "🌿  Analyse leaf image",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None or image_bgr is None,
    )

if predict_clicked and uploaded_file is not None and image_bgr is not None:
    try:
        with st.spinner("Looking closely at the leaf..."):
            # Training code resizes to 256x256 and scales pixel values by 225.
            # Keep that same preprocessing convention for inference.
            resized_bgr = cv2.resize(image_bgr, IMAGE_SIZE)
            model_input = resized_bgr.astype(np.float32) / 225.0
            model_input = np.expand_dims(model_input, axis=0)

            model = get_model()
            predictions = np.asarray(model.predict(model_input, verbose=0))
            scores = predictions[0]

            if scores.ndim != 1 or len(scores) != len(CLASS_NAMES):
                raise ValueError(
                    "The model output does not match the three configured disease classes."
                )

            predicted_index = int(np.argmax(scores))
            predicted_class = CLASS_NAMES[predicted_index]
            details = DISEASE_DETAILS[predicted_class]
            model_score = float(scores[predicted_index]) * 100.0

        st.markdown('<div class="section-kicker">02 / Your result</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="result-panel">
                <div class="result-label">MODEL PREDICTION</div>
                <div class="result-name">{details["plant"]} · {details["disease"]}</div>
                <div class="result-description">{details["summary"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        metric_col, detail_col = st.columns([1, 2], gap="large")
        with metric_col:
            st.metric("Model score", f"{model_score:.1f}%")
            st.caption("Softmax score for the selected class; not a calibrated probability of diagnosis.")
        with detail_col:
            st.markdown("**Symptoms to look for**")
            st.write(details["look_for"])

        st.info(
            "This is an AI-generated screening result, not a confirmed diagnosis. "
            "The model only recognises the three classes it was trained on. "
            "For crop treatment decisions, compare symptoms with trusted agricultural "
            "guidance or consult a local agricultural expert."
        )

        with st.expander("See scores for all supported classes"):
            for class_name, score in zip(CLASS_NAMES, scores):
                st.write(f"{class_name.replace('_', ' ')}")
                st.progress(float(np.clip(score, 0.0, 1.0)))
                st.caption(f"{float(score) * 100:.1f}% model score")

    except FileNotFoundError as error:
        st.error(str(error))
    except Exception as error:
        st.error("The image could not be analysed. Please try another clear leaf photo.")
        st.caption(f"Technical detail: {error}")


st.markdown("---")
st.markdown(
    '<p class="fine-print" style="text-align:center">PlantCare AI · Built with Streamlit and a convolutional neural network · Educational prototype</p>',
    unsafe_allow_html=True,
)
