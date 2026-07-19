"""
ui_components.py
----------------
All Streamlit presentation code for StyleLens: theme CSS and render
helpers. Keeping markup here lets app.py stay focused on flow and logic.
"""

import streamlit as st

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,700;1,400&family=Inter:wght@300;400;500;600&display=swap');

/* App-wide font and background */
html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif;
    background: linear-gradient(145deg, #FFF0F5 0%, #FAFAFA 55%, #FFF0F0 100%);
}
[data-testid="stHeader"] { background: transparent !important; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FCE4EC 0%, #F8BBD0 100%) !important;
    border-right: 1px solid #F48FB1 !important;
}
[data-testid="stSidebar"] * { font-family: 'Inter', sans-serif !important; }
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown p {
    color: #880E4F !important;
    font-weight: 500 !important;
}

/* Section headings */
h1, h2, h3 { font-family: 'Playfair Display', serif !important; }
h2 {
    color: #880E4F !important;
    border-bottom: 2px solid #FCE4EC;
    padding-bottom: 0.5rem;
    margin-top: 2rem !important;
}
h3 { color: #AD1457 !important; }

/* Metric card */
[data-testid="stMetric"] {
    background: white;
    border-radius: 16px;
    padding: 1.5rem !important;
    box-shadow: 0 4px 24px rgba(194, 24, 91, 0.09);
    border: 1px solid #FCE4EC;
}
[data-testid="stMetricValue"] {
    font-family: 'Playfair Display', serif !important;
    color: #C2185B !important;
    font-size: 3.2rem !important;
    font-weight: 700 !important;
}
[data-testid="stMetricLabel"] {
    color: #880E4F !important;
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 600 !important;
}

/* Progress bar */
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #F48FB1, #C2185B, #880E4F) !important;
    border-radius: 4px !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #FCE4EC !important;
    border-radius: 12px;
    overflow: hidden;
}

/* File uploader */
[data-testid="stFileUploader"] section {
    border: 2px dashed #F48FB1 !important;
    border-radius: 14px !important;
    background: white !important;
}

/* Alert / info boxes */
.stAlert { border-radius: 12px !important; }

/* Spinner */
[data-testid="stSpinner"] { color: #C2185B !important; }

/* Caption text */
.stCaptionContainer p { color: #9E9E9E !important; font-size: 0.78rem !important; }

/* Divider */
hr { border-color: #FCE4EC !important; }
</style>
"""


def inject_css() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)


def render_header() -> None:
    st.markdown("""
    <div style="text-align:center; padding:2.5rem 0 1.8rem 0;">
        <div style="font-family:'Playfair Display',serif; font-size:3.6rem; font-weight:700;
                    color:#C2185B; line-height:1; letter-spacing:-0.01em; margin-bottom:0.6rem;">
            ✦ StyleLens
        </div>
        <div style="font-family:'Inter',sans-serif; font-size:0.85rem; font-weight:600;
                    letter-spacing:0.3em; text-transform:uppercase; color:#AD1457;">
            Outfit Detection &nbsp;·&nbsp; Color Story &nbsp;·&nbsp; Harmony Score
        </div>
        <div style="width:72px; height:2px;
                    background:linear-gradient(90deg,#F48FB1,#C2185B);
                    margin:1.1rem auto 0 auto; border-radius:2px;"></div>
    </div>
    """, unsafe_allow_html=True)


def render_empty_state() -> None:
    st.markdown(
        """<div style="text-align:center; padding:4rem 2rem;
                background:white; border-radius:16px;
                border:1px solid #FCE4EC; margin-top:1rem;">
            <div style="font-size:2.5rem; margin-bottom:0.8rem;">👗</div>
            <div style="font-family:'Playfair Display',serif; font-size:1.3rem;
                color:#C2185B; font-weight:700; margin-bottom:0.4rem;">
                Start your style analysis
            </div>
            <div style="font-family:'Inter',sans-serif; font-size:0.9rem;
                color:#9E9E9E; max-width:360px; margin:0 auto; line-height:1.6;">
                Upload a full-body outfit photo for clothing detection,
                color story, and harmony scoring.
            </div>
        </div>""",
        unsafe_allow_html=True,
    )


def render_color_story(rows: list) -> None:
    """Big, labeled color swatches — the 'Color Story' section.

    Patterned garments get a split swatch showing primary and secondary.
    """
    if not rows:
        st.info("No colors to display.")
        return

    cols = st.columns(len(rows))
    for col, row in zip(cols, rows):
        patterned = row.get("is_patterned") and row.get("secondary_hex")
        if patterned:
            swatch_bg = (f"linear-gradient(135deg, {row['hex']} 50%, "
                         f"{row['secondary_hex']} 50%)")
            color_line = (f"{row['color_name'].title()} + "
                          f"{row['secondary_color_name'].title()}")
        else:
            swatch_bg = row["hex"]
            color_line = f"{row['color_name'].title()} &nbsp;·&nbsp; {row['hex']}"

        with col:
            st.markdown(
                f"""<div style="background:{swatch_bg}; height:90px; border-radius:14px;
                        box-shadow:0 6px 20px rgba(0,0,0,0.13); margin-bottom:10px;"></div>
                    <div style="font-family:'Inter',sans-serif; font-size:0.88rem;
                        font-weight:600; color:#880E4F; margin-bottom:2px;">
                        {row['item'].title()}{' · patterned' if patterned else ''}
                    </div>
                    <div style="font-family:'Inter',sans-serif; font-size:0.78rem; color:#9E9E9E;">
                        {color_line}
                    </div>""",
                unsafe_allow_html=True,
            )


def render_score_badge(score: int, category: str) -> None:
    """Colored badge next to the score based on range and category."""
    thresholds = [(85, "#C2185B", "Chic"), (72, "#E91E63", "Stylish"),
                  (58, "#FF9800", "Works"), (0, "#9E9E9E", "Needs Work")]
    color, label = next((c, l) for threshold, c, l in thresholds if score >= threshold)

    category_labels = {
        "all_neutral": "Neutral Palette",
        "neutral_accent": "Neutral + Accent",
        "monochromatic": "Monochromatic",
        "analogous": "Analogous",
        "complementary": "Complementary",
        "split_comp": "Split Complementary",
        "clashing": "Clashing",
        "single": "Single Item",
        "none": "—",
    }
    cat_label = category_labels.get(category, category.replace("_", " ").title())

    st.markdown(
        f"""<div style="display:flex; gap:10px; align-items:center; margin-bottom:0.8rem;">
            <span style="background:{color}; color:white; font-family:'Inter',sans-serif;
                font-size:0.78rem; font-weight:700; letter-spacing:0.08em;
                text-transform:uppercase; padding:4px 12px; border-radius:20px;">
                {label}
            </span>
            <span style="background:#FCE4EC; color:#880E4F; font-family:'Inter',sans-serif;
                font-size:0.78rem; font-weight:600; padding:4px 12px; border-radius:20px;">
                {cat_label}
            </span>
        </div>""",
        unsafe_allow_html=True,
    )


def render_feedback(notes: list) -> None:
    for note in notes:
        st.markdown(
            f"""<div style="font-family:'Inter',sans-serif; font-size:0.88rem; color:#4A4A4A;
                    border-left:3px solid #F48FB1; padding:0.4rem 0.75rem; margin:0.35rem 0;
                    background:white; border-radius:0 8px 8px 0;">
                {note}
            </div>""",
            unsafe_allow_html=True,
        )


def render_ai_analysis(analysis: dict, score: int) -> None:
    """Render the full AI outfit analysis block."""

    # ── Color theory ──────────────────────────────────────────────────────────
    st.markdown(
        "<div style='font-family:Inter,sans-serif; font-size:0.75rem; font-weight:700;"
        " letter-spacing:0.15em; text-transform:uppercase; color:#AD1457;"
        " margin-bottom:0.6rem;'>🎨 Color Theory</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""<div style="font-family:'Inter',sans-serif; font-size:0.9rem; line-height:1.7;
                color:#2D2D2D; background:#FFF8FB; border-left:4px solid #E91E63;
                padding:0.9rem 1.1rem; border-radius:0 12px 12px 0; margin-bottom:1rem;">
            {analysis.get('color_theory', '')}
        </div>""",
        unsafe_allow_html=True,
    )

    # ── Designer context ──────────────────────────────────────────────────────
    st.markdown(
        "<div style='font-family:Inter,sans-serif; font-size:0.75rem; font-weight:700;"
        " letter-spacing:0.15em; text-transform:uppercase; color:#AD1457;"
        " margin-bottom:0.6rem;'>👗 Designer Perspective</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""<div style="font-family:'Playfair Display',serif; font-style:italic;
                font-size:0.95rem; line-height:1.7; color:#5D4037;
                background:#FFF3E0; border-left:4px solid #FF9800;
                padding:0.9rem 1.1rem; border-radius:0 12px 12px 0; margin-bottom:1.2rem;">
            {analysis.get('designer_context', '')}
        </div>""",
        unsafe_allow_html=True,
    )

    # ── Fix suggestions / elevate tip ─────────────────────────────────────────
    fixes = analysis.get("fix_suggestions", [])
    if fixes:
        if score < 70:
            st.markdown(
                "<div style='font-family:Inter,sans-serif; font-size:0.75rem; font-weight:700;"
                " letter-spacing:0.15em; text-transform:uppercase; color:#C2185B;"
                " margin-bottom:0.6rem;'>💡 How to Fix It</div>",
                unsafe_allow_html=True,
            )
            for fix in fixes:
                st.markdown(
                    f"""<div style="font-family:'Inter',sans-serif; font-size:0.88rem;
                            line-height:1.65; color:#2D2D2D;
                            background:white; border:1px solid #FCE4EC;
                            border-left:4px solid #C2185B;
                            padding:0.75rem 1rem; border-radius:0 10px 10px 0;
                            margin-bottom:0.5rem;">
                        {fix}
                    </div>""",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                "<div style='font-family:Inter,sans-serif; font-size:0.75rem; font-weight:700;"
                " letter-spacing:0.15em; text-transform:uppercase; color:#2E7D32;"
                " margin-bottom:0.6rem;'>✨ Elevate It</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""<div style="font-family:'Inter',sans-serif; font-size:0.88rem;
                        line-height:1.65; color:#2D2D2D;
                        background:#F1F8E9; border-left:4px solid #66BB6A;
                        padding:0.75rem 1rem; border-radius:0 10px 10px 0; margin-bottom:1.2rem;">
                    {fixes[0]}
                </div>""",
                unsafe_allow_html=True,
            )

    # ── Occasions ─────────────────────────────────────────────────────────────
    suitable = analysis.get("suitable_occasions", [])
    avoid = analysis.get("avoid_occasions", [])

    if suitable or avoid:
        st.markdown(
            "<div style='font-family:Inter,sans-serif; font-size:0.75rem; font-weight:700;"
            " letter-spacing:0.15em; text-transform:uppercase; color:#AD1457;"
            " margin:1.2rem 0 0.7rem 0;'>📅 Occasion Guide</div>",
            unsafe_allow_html=True,
        )
        col_wear, col_skip = st.columns(2)

        with col_wear:
            st.markdown(
                "<div style='font-family:Inter,sans-serif; font-size:0.8rem; font-weight:700;"
                " color:#2E7D32; margin-bottom:0.5rem;'>✓ Wear this for</div>",
                unsafe_allow_html=True,
            )
            for occasion in suitable:
                st.markdown(
                    f"""<div style="font-family:'Inter',sans-serif; font-size:0.85rem;
                            color:#2D2D2D; padding:0.35rem 0.7rem; margin-bottom:0.3rem;
                            background:#F1F8E9; border-radius:8px; line-height:1.5;">
                        {occasion}
                    </div>""",
                    unsafe_allow_html=True,
                )

        with col_skip:
            st.markdown(
                "<div style='font-family:Inter,sans-serif; font-size:0.8rem; font-weight:700;"
                " color:#C62828; margin-bottom:0.5rem;'>✗ Skip this for</div>",
                unsafe_allow_html=True,
            )
            for occasion in avoid:
                st.markdown(
                    f"""<div style="font-family:'Inter',sans-serif; font-size:0.85rem;
                            color:#2D2D2D; padding:0.35rem 0.7rem; margin-bottom:0.3rem;
                            background:#FFEBEE; border-radius:8px; line-height:1.5;">
                        {occasion}
                    </div>""",
                    unsafe_allow_html=True,
                )


def render_occasion_fit(fit: dict, occasion: str) -> None:
    """Render the occasion-fit score + explanation."""
    score = fit.get("score", 0)
    verdict = fit.get("verdict", "")
    explanation = fit.get("explanation", "")

    # Colour the score badge by range
    if score >= 8:
        badge_color, bg = "#2E7D32", "#F1F8E9"
    elif score >= 6:
        badge_color, bg = "#F57F17", "#FFFDE7"
    elif score >= 4:
        badge_color, bg = "#E65100", "#FFF3E0"
    else:
        badge_color, bg = "#C62828", "#FFEBEE"

    st.markdown(
        f"""<div style="background:{bg}; border:1px solid {badge_color}33;
                border-radius:14px; padding:1.1rem 1.3rem; margin-top:0.8rem;">
            <div style="display:flex; align-items:center; gap:12px; margin-bottom:0.7rem;">
                <div style="font-family:'Playfair Display',serif; font-size:2rem;
                    font-weight:700; color:{badge_color}; line-height:1;">
                    {score}/10
                </div>
                <div>
                    <div style="font-family:'Inter',sans-serif; font-size:0.78rem;
                        font-weight:700; text-transform:uppercase; letter-spacing:0.1em;
                        color:{badge_color};">{verdict}</div>
                    <div style="font-family:'Inter',sans-serif; font-size:0.78rem;
                        color:#9E9E9E; margin-top:2px;">for "{occasion}"</div>
                </div>
            </div>
            <div style="font-family:'Inter',sans-serif; font-size:0.88rem;
                line-height:1.65; color:#2D2D2D;">
                {explanation}
            </div>
        </div>""",
        unsafe_allow_html=True,
    )


def render_missing_key_notice() -> None:
    st.markdown(
        """<div style="background:#FFF3E0; border:1px solid #FFB74D; border-radius:12px;
                padding:1rem 1.2rem; font-family:'Inter',sans-serif; font-size:0.88rem;
                color:#5D4037; line-height:1.6;">
            <b>AI analysis requires an Anthropic API key.</b><br>
            Set it in your terminal before launching the app:<br>
            <code style="background:#FFE0B2; padding:2px 6px; border-radius:4px;">export ANTHROPIC_API_KEY=sk-ant-...</code><br>
            Get a key at <b>console.anthropic.com</b>.
        </div>""",
        unsafe_allow_html=True,
    )
