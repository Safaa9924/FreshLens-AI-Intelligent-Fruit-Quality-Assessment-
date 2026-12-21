# ============================================================
# FreshLens AI — UI Components
# ============================================================
"""
Streamlit UI components for the FreshLens AI fruit-freshness app,
built on a small custom design system (see `inject_custom_css`)
instead of Streamlit's default widget styling.

Design tokens
-------------
Color:
    --fl-bg        #FFFFFF   page background
    --fl-bg-soft   #F7F5F1   sidebar / card background
    --fl-ink       #1C1B1A   primary text
    --fl-ink-soft  #6B6560   secondary text / captions
    --fl-border    #E7E3DC   hairline borders / dividers
    --fl-fresh     #3F7D58   "Fresh" result color
    --fl-rotten    #B5482A   "Rotten" result color
Type:
    Fraunces    — display serif, headlines only (used with restraint)
    Inter       — body text, UI labels
    IBM Plex Mono — numbers, confidence %, eyebrow labels
"""

from __future__ import annotations

import os
from typing import Dict

import streamlit as st

from src.config import (
    PROJECT_NAME,
    PROJECT_DESCRIPTION,
    MODEL_NAME,
    MODEL_TYPE,
    MODEL_ACCURACY,
    DATASET_SIZE,
    SUPPORTED_FRUITS,
)

# ============================================================
# Constants
# ============================================================

LOGO_PATH = "assets/logo.png"
FRUIT_ICONS = {
    "banana": "🍌",
    "mango": "🥭",
    "orange": "🍊",
}


# ============================================================
# Global styling (call once, right after st.set_page_config)
# ============================================================

def inject_custom_css() -> None:
    """Inject the shared design system so every component shares one look."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@500;600&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap');

        :root {
            --fl-bg: #FFFFFF;
            --fl-bg-soft: #F7F5F1;
            --fl-ink: #1C1B1A;
            --fl-ink-soft: #6B6560;
            --fl-border: #E7E3DC;
            --fl-fresh: #3F7D58;
            --fl-fresh-bg: #EAF3ED;
            --fl-rotten: #B5482A;
            --fl-rotten-bg: #F6E9E3;
        }

        html, body, [class*="css"], .stMarkdown, .stText {
            font-family: 'Inter', sans-serif;
        }

        /* ---- typography helpers ---- */
        .fl-eyebrow {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--fl-ink-soft);
            margin-bottom: 0.4rem;
        }
        .fl-hero-title {
            font-family: 'Fraunces', serif;
            font-weight: 600;
            font-size: 2.5rem;
            line-height: 1.15;
            color: var(--fl-ink);
            margin: 0 0 0.6rem 0;
        }
        .fl-hero-sub {
            font-size: 1.02rem;
            color: var(--fl-ink-soft);
            max-width: 640px;
            line-height: 1.6;
        }
        .fl-section-title {
            font-family: 'Fraunces', serif;
            font-weight: 600;
            font-size: 1.3rem;
            color: var(--fl-ink);
            margin: 0 0 0.8rem 0;
        }
        hr.fl-divider {
            border: none;
            border-top: 1px solid var(--fl-border);
            margin: 1.7rem 0;
        }

        /* ---- cards ---- */
        .fl-card {
            padding: 1.3rem 1.5rem;
            border-radius: 0.6rem;
            border: 1px solid var(--fl-border);
            background: var(--fl-bg-soft);
        }

        /* ---- result badge ---- */
        .fl-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.3rem 0.8rem;
            border-radius: 999px;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .fl-badge--fresh { background: var(--fl-fresh-bg); color: var(--fl-fresh); }
        .fl-badge--rotten { background: var(--fl-rotten-bg); color: var(--fl-rotten); }

        .fl-result-title {
            font-family: 'Fraunces', serif;
            font-size: 1.6rem;
            font-weight: 600;
            color: var(--fl-ink);
            margin: 0.6rem 0 0.15rem 0;
        }
        .fl-confidence-num {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.2rem;
            font-weight: 600;
            color: var(--fl-ink);
        }

        /* ---- bars ---- */
        .fl-bar-track {
            width: 100%;
            height: 0.5rem;
            background: var(--fl-border);
            border-radius: 999px;
            overflow: hidden;
            margin: 0.4rem 0 0.1rem 0;
        }
        .fl-bar-fill { height: 100%; border-radius: 999px; }

        .fl-prob-row { display: flex; align-items: center; gap: 0.9rem; margin-bottom: 0.6rem; }
        .fl-prob-label {
            width: 150px; flex-shrink: 0;
            font-size: 0.85rem; color: var(--fl-ink);
        }
        .fl-prob-track {
            flex: 1; height: 0.45rem; background: var(--fl-border);
            border-radius: 999px; overflow: hidden;
        }
        .fl-prob-fill { height: 100%; border-radius: 999px; background: var(--fl-ink); }
        .fl-prob-fill--top { background: var(--fl-fresh); }
        .fl-prob-value {
            width: 50px; flex-shrink: 0; text-align: right;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.8rem; color: var(--fl-ink-soft);
        }

        /* ---- chips (supported fruits) ---- */
        .fl-chip-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.5rem; }
        .fl-chip {
            display: inline-flex; align-items: center; gap: 0.4rem;
            padding: 0.32rem 0.7rem; border-radius: 999px;
            background: var(--fl-bg); border: 1px solid var(--fl-border);
            font-size: 0.82rem; color: var(--fl-ink);
        }

        /* ---- spec rows (sidebar model info) ---- */
        .fl-spec-row {
            display: flex; justify-content: space-between; align-items: baseline;
            font-size: 0.85rem; padding: 0.4rem 0;
            border-bottom: 1px solid var(--fl-border);
        }
        .fl-spec-row:last-child { border-bottom: none; }
        .fl-spec-label { color: var(--fl-ink-soft); }
        .fl-spec-value { font-weight: 600; color: var(--fl-ink); font-family: 'IBM Plex Mono', monospace; }

        /* ---- pipeline steps ---- */
        .fl-steps { list-style: none; margin: 0.3rem 0 0 0; padding: 0; border-left: 2px solid var(--fl-border); }
        .fl-step { position: relative; padding: 0 0 1.15rem 1.4rem; font-size: 0.92rem; color: var(--fl-ink); }
        .fl-step:last-child { padding-bottom: 0; }
        .fl-step::before {
            content: attr(data-n);
            position: absolute; left: -0.9rem; top: -0.1rem;
            width: 1.75rem; height: 1.75rem; border-radius: 50%;
            background: var(--fl-bg); border: 2px solid var(--fl-ink); color: var(--fl-ink);
            font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; font-weight: 600;
            display: flex; align-items: center; justify-content: center;
        }

        /* ---- streamlit element overrides ---- */
        section[data-testid="stSidebar"] {
            background: var(--fl-bg-soft);
            border-right: 1px solid var(--fl-border);
        }
        [data-testid="stFileUploader"] {
            border: 1px dashed var(--fl-border);
            border-radius: 0.6rem;
            padding: 0.3rem;
            background: var(--fl-bg-soft);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Sidebar
# ============================================================

def sidebar() -> None:
    """Render the app sidebar: branding, model spec sheet, supported fruits."""
    with st.sidebar:
        if os.path.exists(LOGO_PATH):
            st.image(LOGO_PATH, width=120)

        st.markdown(f'<div class="fl-eyebrow">Project</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="fl-section-title" style="font-size:1.15rem;">{PROJECT_NAME}</div>',
                    unsafe_allow_html=True)
        st.markdown(f'<p style="font-size:0.86rem; color:var(--fl-ink-soft); line-height:1.5;">'
                    f'{PROJECT_DESCRIPTION}</p>', unsafe_allow_html=True)

        st.markdown('<hr class="fl-divider" style="margin:1.2rem 0;">', unsafe_allow_html=True)

        st.markdown('<div class="fl-eyebrow">Model</div>', unsafe_allow_html=True)
        spec_rows = [
            ("Architecture", MODEL_NAME),
            ("Technique", MODEL_TYPE),
            ("Accuracy", MODEL_ACCURACY),
            ("Dataset", DATASET_SIZE),
        ]
        rows_html = "".join(
            f'<div class="fl-spec-row"><span class="fl-spec-label">{label}</span>'
            f'<span class="fl-spec-value">{value}</span></div>'
            for label, value in spec_rows
        )
        st.markdown(rows_html, unsafe_allow_html=True)

        st.markdown('<hr class="fl-divider" style="margin:1.2rem 0;">', unsafe_allow_html=True)

        st.markdown('<div class="fl-eyebrow">Supported Fruits</div>', unsafe_allow_html=True)
        chips = "".join(
            f'<span class="fl-chip">{FRUIT_ICONS.get(str(fruit).lower(), "🍏")} {fruit}</span>'
            for fruit in SUPPORTED_FRUITS
        )
        st.markdown(f'<div class="fl-chip-row">{chips}</div>', unsafe_allow_html=True)


# ============================================================
# Hero Section
# ============================================================

def hero() -> None:
    """Render the landing hero section."""
    st.markdown('<div class="fl-eyebrow">Computer Vision · Quality Inspection</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="fl-hero-title">FreshLens AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="fl-hero-sub">A Computer Vision system that classifies fruit freshness '
        'from a single photo, built to help supermarkets, farmers, and food warehouses '
        'automate quality inspection and cut down on food waste.</p>',
        unsafe_allow_html=True,
    )
    st.markdown('<hr class="fl-divider">', unsafe_allow_html=True)


# ============================================================
# Prediction Card
# ============================================================

def prediction_card(result: str, confidence: float) -> None:
    """
    Render the main prediction result.

    Args:
        result: Predicted label, e.g. "Fresh_Banana" or "Rotten_Mango".
        confidence: Model confidence as a float between 0 and 1.
    """
    confidence = max(0.0, min(1.0, confidence))
    is_fresh = "Fresh" in result
    label = result.replace("_", " ")

    badge_class = "fl-badge--fresh" if is_fresh else "fl-badge--rotten"
    badge_text = "Fresh" if is_fresh else "Rotten"
    bar_color = "var(--fl-fresh)" if is_fresh else "var(--fl-rotten)"

    st.markdown(
        f"""
        <div class="fl-card">
            <span class="fl-badge {badge_class}">{badge_text}</span>
            <div class="fl-result-title">{label}</div>
            <div class="fl-confidence-num">{confidence * 100:.1f}% confidence</div>
            <div class="fl-bar-track">
                <div class="fl-bar-fill" style="width:{confidence * 100:.1f}%; background:{bar_color};"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Unsupported Fruit
# ============================================================

def unsupported() -> None:
    """Render a message when the model isn't confident the image matches a supported fruit."""
    chips = "".join(
        f'<span class="fl-chip">{FRUIT_ICONS.get(str(fruit).lower(), "🍏")} {fruit}</span>'
        for fruit in SUPPORTED_FRUITS
    )
    st.markdown(
        f"""
        <div class="fl-card" style="border-color: var(--fl-rotten-bg);">
            <span class="fl-badge fl-badge--rotten">Not confident</span>
            <div class="fl-result-title" style="font-size:1.25rem;">Couldn't identify this image reliably</div>
            <p style="font-size:0.88rem; color:var(--fl-ink-soft); margin:0.4rem 0 0.6rem 0;">
                Try a clear, well-lit photo of one of the supported fruits:
            </p>
            <div class="fl-chip-row">{chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Probability Table
# ============================================================

def probability_table(probabilities: Dict[str, float]) -> None:
    """Render a sorted breakdown of class probabilities as custom bars."""
    st.markdown('<div class="fl-section-title">Prediction breakdown</div>', unsafe_allow_html=True)

    sorted_probs = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)

    rows = []
    for i, (label, prob) in enumerate(sorted_probs):
        prob = max(0.0, min(1.0, prob))
        fill_class = "fl-prob-fill fl-prob-fill--top" if i == 0 else "fl-prob-fill"
        rows.append(
            f'<div class="fl-prob-row">'
            f'<span class="fl-prob-label">{label.replace("_", " ")}</span>'
            f'<div class="fl-prob-track"><div class="{fill_class}" style="width:{prob * 100:.1f}%;"></div></div>'
            f'<span class="fl-prob-value">{prob * 100:.1f}%</span>'
            f'</div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


# ============================================================
# About
# ============================================================

def about() -> None:
    """Render the 'About' expander section."""
    with st.expander("About this project"):
        st.markdown(
            """
FreshLens AI is a Deep Learning project built with **TensorFlow** and
**MobileNetV2**, designed to automatically detect whether fruits are
**Fresh** or **Rotten** using Computer Vision.

**Why it's useful**

- Reduces food waste in retail and warehouses
- Speeds up manual quality inspection
- Gives consistent, repeatable freshness calls
"""
        )


# ============================================================
# How It Works
# ============================================================

def how_it_works() -> None:
    """Render the inference pipeline as a numbered, connected step list."""
    steps = (
        "Upload a photo of the fruit",
        "Image is resized and prepared for the model",
        "MobileNetV2 extracts visual features",
        "A classifier scores all 6 fresh/rotten classes",
        "The highest-confidence class is returned",
    )

    with st.expander("How it works"):
        items = "".join(
            f'<li class="fl-step" data-n="{i}">{step}</li>'
            for i, step in enumerate(steps, start=1)
        )
        st.markdown(f'<ul class="fl-steps">{items}</ul>', unsafe_allow_html=True)


# ============================================================
# Footer
# ============================================================

def footer() -> None:
    """Render the app footer."""
    st.markdown('<hr class="fl-divider">', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.8rem; color:var(--fl-ink-soft);">'
        'FreshLens AI — course project.</p>',  # TODO: replace with your name / team + course
        unsafe_allow_html=True,
    )