# ============================================================
# FreshLens AI
# Main Application
# ============================================================

import streamlit as st
from PIL import Image

from src.preprocessing import preprocess_image
from src.predictor import predict

from src.ui import (
    inject_custom_css,
    sidebar,
    hero,
    prediction_card,
    probability_table,
    unsupported,
    about,
    how_it_works,
    footer
)

# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="FreshLens AI",
    page_icon="🍌",
    layout="wide"
)

inject_custom_css()

# ============================================================
# Sidebar
# ============================================================

sidebar()

# ============================================================
# Hero
# ============================================================

hero()

# ============================================================
# Upload Section
# ============================================================

st.markdown('<div class="fl-eyebrow">Step 1</div>', unsafe_allow_html=True)
st.markdown('<div class="fl-section-title">Upload a fruit photo</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)

# ============================================================
# Prediction
# ============================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 1])

    with col1:

        st.image(
            image,
            caption="Uploaded image",
            use_container_width=True
        )

    with st.spinner("Analyzing image..."):

        image_array = preprocess_image(image)

        result = predict(image_array)

    with col2:

        if result["supported"]:

            prediction_card(
                result["class"],
                result["confidence"]
            )

        else:

            unsupported()

    st.markdown('<hr class="fl-divider">', unsafe_allow_html=True)

    # ========================================================
    # Probability Table
    # ========================================================

    probability_table(
        result["probabilities"]
    )

# ============================================================
# About Project
# ============================================================

about()

# ============================================================
# How It Works
# ============================================================

how_it_works()

# ============================================================
# Footer
# ============================================================

footer()