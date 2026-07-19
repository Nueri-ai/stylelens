"""
app.py
------
Streamlit UI for StyleLens — fashion-forward outfit color analysis.

All presentation markup lives in ui_components.py; this file handles
application flow: model loading, upload, detection, scoring, AI analysis.

Run with:
    streamlit run app.py
"""

import hashlib
import logging
import os

import pandas as pd
import streamlit as st

from config import DEFAULT_CONF, MODEL_PATH
from predict import analyze_image, load_model
from scoring import score_outfit
from suggestions import get_occasion_fit, get_outfit_analysis
from ui_components import (
    inject_css,
    render_ai_analysis,
    render_color_story,
    render_empty_state,
    render_feedback,
    render_header,
    render_missing_key_notice,
    render_occasion_fit,
    render_score_badge,
)
from utils import format_results, pil_to_rgb_array

logger = logging.getLogger(__name__)

st.set_page_config(page_title="StyleLens", page_icon="✦", layout="wide")
inject_css()


@st.cache_resource(show_spinner=False)
def get_model(model_path: str):
    return load_model(model_path)


def outfit_palette(rows: list) -> list:
    """
    Colors used for harmony scoring: every primary color, plus the
    secondary color of patterned garments (a red-striped white shirt
    really does bring red into the outfit).
    """
    colors = [r["rgb"] for r in rows if r["rgb"] is not None]
    colors += [
        r["secondary_rgb"]
        for r in rows
        if r.get("is_patterned") and r.get("secondary_rgb") is not None
    ]
    return colors


def _render_ai_section(rows: list, score: int, category: str) -> None:
    """Full AI section: analysis button, results, and occasion input."""
    st.markdown("---")
    st.subheader("AI Style Analysis")

    if not os.environ.get("ANTHROPIC_API_KEY"):
        render_missing_key_notice()
        return

    # Stable key that identifies this outfit's analysis
    ai_outfit_key = hashlib.md5(
        (str([(r["item"], r["hex"]) for r in rows]) + category + str(score)).encode()
    ).hexdigest()

    # Invalidate old analysis when a new outfit is uploaded
    if st.session_state.get("_ai_outfit_key") != ai_outfit_key:
        st.session_state.pop("_ai_analysis", None)
        st.session_state.pop("_occasion_fit", None)
        st.session_state.pop("_occasion_text", None)

    have_analysis = "_ai_analysis" in st.session_state

    btn_label = "↺ Regenerate Analysis" if have_analysis else "✦ Analyze with AI"
    if st.button(btn_label, key="ai_btn"):
        with st.spinner("Consulting your style advisor..."):
            try:
                analysis = get_outfit_analysis(rows, score, category)
                st.session_state["_ai_outfit_key"] = ai_outfit_key
                st.session_state["_ai_analysis"] = analysis
                st.session_state.pop("_occasion_fit", None)
            except Exception as exc:
                logger.exception("AI analysis failed")
                st.error(f"Analysis failed: {exc}")

    if "_ai_analysis" in st.session_state:
        render_ai_analysis(st.session_state["_ai_analysis"], score)

        # ── Occasion fit input ─────────────────────────────────────────────────
        st.markdown(
            """<div style="font-family:'Inter',sans-serif; font-size:0.75rem; font-weight:700;
                    letter-spacing:0.15em; text-transform:uppercase; color:#AD1457;
                    margin:1.5rem 0 0.5rem 0;">🗓 Check Occasion Fit (optional)</div>""",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div style='font-family:Inter,sans-serif; font-size:0.83rem; color:#9E9E9E;"
            " margin-bottom:0.6rem;'>Describe where you plan to wear this outfit — "
            "get a fit score and explanation grounded in dress codes.</div>",
            unsafe_allow_html=True,
        )

        occ_col, btn_col = st.columns([4, 1])
        with occ_col:
            occasion_text = st.text_input(
                "Occasion",
                placeholder="e.g. 'friend's outdoor wedding' or 'first day at a law firm'",
                label_visibility="collapsed",
                key="occasion_input",
            )
        with btn_col:
            check_clicked = st.button("Check ▶", key="occasion_btn")

        if check_clicked and occasion_text.strip():
            with st.spinner("Checking occasion fit..."):
                try:
                    fit = get_occasion_fit(rows, score, category, occasion_text.strip())
                    st.session_state["_occasion_fit"] = fit
                    st.session_state["_occasion_text"] = occasion_text.strip()
                except Exception as exc:
                    logger.exception("Occasion check failed")
                    st.error(f"Occasion check failed: {exc}")

        if "_occasion_fit" in st.session_state:
            render_occasion_fit(
                st.session_state["_occasion_fit"],
                st.session_state.get("_occasion_text", ""),
            )


def render_sidebar() -> float:
    with st.sidebar:
        st.markdown(
            "<div style='font-family:Playfair Display,serif; font-size:1.2rem;"
            " color:#880E4F; font-weight:700; margin-bottom:0.5rem;'>Settings</div>",
            unsafe_allow_html=True,
        )
        conf = st.slider(
            "Detection confidence",
            min_value=0.05, max_value=0.95, value=DEFAULT_CONF, step=0.05,
            help="Lower this if no items are detected. Higher values reduce false positives.",
        )
        st.markdown("---")
        st.markdown(
            "<div style='font-size:0.8rem; color:#880E4F; line-height:1.6;'>"
            "<b>About StyleLens</b><br>"
            "StyleLens analyzes clothing colors and their harmony. "
            "It never judges the person wearing the outfit.</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div style='font-size:0.75rem; color:#AD1457; margin-top:0.75rem;'>"
            "Detects 12 garment classes: T-shirts, shirts, sweaters, jackets, "
            "pants, shorts, dresses (short/midi/long), and skirts "
            "(short/midi/long).</div>",
            unsafe_allow_html=True,
        )
    return conf


def main() -> None:
    render_header()
    conf = render_sidebar()

    # Model check
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"No YOLO model found at `{MODEL_PATH}`. "
            "Train a model with `train.py` or place `best.pt` in the `models/` folder."
        )
        st.stop()

    try:
        model = get_model(MODEL_PATH)
    except Exception as exc:
        logger.exception("Model load failed")
        st.error(f"Failed to load model: {exc}")
        st.stop()

    # Upload zone
    uploaded = st.file_uploader(
        "Upload an outfit image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Best results with full-body, well-lit photos on a simple background.",
    )

    if uploaded is None:
        render_empty_state()
        return

    try:
        from PIL import Image
        pil_image = Image.open(uploaded)
        image_rgb = pil_to_rgb_array(pil_image)
    except Exception:
        st.error("Could not read that image. Please try a different file.")
        return

    # Cache detection results keyed by image content + confidence so YOLO
    # doesn't rerun every time an unrelated widget (e.g. the sidebar slider)
    # triggers a Streamlit rerun.
    cache_key = hashlib.md5(uploaded.getvalue()).hexdigest() + f"_{conf}"
    if st.session_state.get("_cache_key") != cache_key:
        with st.spinner("Analyzing your outfit..."):
            detections, annotated = analyze_image(model, image_rgb, conf=conf)
        st.session_state["_cache_key"] = cache_key
        st.session_state["_detections"] = detections
        st.session_state["_annotated"] = annotated

    detections = st.session_state["_detections"]
    annotated = st.session_state["_annotated"]

    # Original + annotated side by side
    left, right = st.columns(2)
    with left:
        st.subheader("Original")
        st.image(image_rgb, use_container_width=True)
    with right:
        st.subheader("Detected Items")
        st.image(annotated if detections else image_rgb, use_container_width=True)

    if not detections:
        st.warning(
            "No clothing items were detected. "
            "Try lowering the confidence slider in the sidebar, "
            "or upload a clearer, full-body photo."
        )
        return

    rows = format_results(detections)

    st.markdown("---")

    # Detected pieces table
    st.subheader("Detected Pieces")
    df = pd.DataFrame(rows)
    df["pattern"] = df.apply(
        lambda r: f"+ {r['secondary_color_name']}" if r["is_patterned"] else "—",
        axis=1,
    )
    df = df[["item", "confidence", "color_name", "hex", "pattern"]]
    df.columns = ["Garment", "Confidence", "Color", "Hex", "Pattern"]
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Color Story
    st.subheader("Color Story")
    render_color_story(rows)

    st.markdown("---")

    # Harmony Score — secondary colors of patterned garments count too.
    result = score_outfit(outfit_palette(rows))

    st.subheader("Harmony Score")
    render_score_badge(result["score"], result["category"])

    score_col, notes_col = st.columns([1, 2])
    with score_col:
        st.metric(label="Color Harmony (0 – 100)", value=result["score"])
        st.progress(result["score"] / 100)
    with notes_col:
        st.markdown(
            "<div style='font-family:Inter,sans-serif; font-size:0.78rem; font-weight:700;"
            " letter-spacing:0.12em; text-transform:uppercase; color:#AD1457;"
            " margin-bottom:0.5rem;'>Style Notes</div>",
            unsafe_allow_html=True,
        )
        render_feedback(result["feedback"])

    st.markdown(
        "<div style='font-family:Inter,sans-serif; font-size:0.72rem; color:#BDBDBD;"
        " margin-top:1.5rem; text-align:center;'>"
        "Score reflects color harmony only — not a judgment of fashion, beauty, or the person.</div>",
        unsafe_allow_html=True,
    )

    _render_ai_section(rows, result["score"], result["category"])


if __name__ == "__main__":
    main()
