"""
scoring.py
----------
Outfit color harmony scorer using HSL color theory.

Scoring approach:
1. Convert each detected color to HSL space.
2. Separate colors into "neutrals" (low saturation or extreme lightness)
   and "chromatic" (saturated) colors.
3. Classify the chromatic subset into a palette type based on hue relationships.
4. Assign a score range per palette type, then adjust for lightness balance,
   palette size, and number of strong colors.

Score ranges by palette type:
  all_neutral       72-82  — safe and clean, but limited color story
  neutral_accent    84-95  — one accent + neutrals, a classic formula
  monochromatic     80-92  — same hue family, polished
  analogous         75-86  — adjacent hues, naturally harmonious
  complementary     68-84  — opposite hues, bold contrast
  split_comp        60-76  — complex multi-color mix
  clashing          38-58  — unrelated strong hues
"""

import colorsys
from itertools import combinations

from color_analysis import get_color_name


# ── HSL helpers ───────────────────────────────────────────────────────────────

def _rgb_to_hsl(rgb):
    """Return (hue 0-360, saturation 0-100, lightness 0-100) from (R,G,B) 0-255."""
    r, g, b = [x / 255.0 for x in rgb]
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return h * 360, s * 100, l * 100


def _hue_distance(h1, h2):
    """Smallest angular distance between two hues on the color wheel (0–180)."""
    diff = abs(h1 - h2) % 360
    return min(diff, 360 - diff)


def _is_chromatic(h, s, l):
    """True when a color carries enough saturation to read as a distinct hue."""
    return s >= 20 and 10 < l < 92


# ── Palette classification ────────────────────────────────────────────────────

def _classify_palette(hsl_list):
    """
    Classify a palette of HSL colors into a harmony category.

    Returns one of:
        'all_neutral', 'neutral_accent', 'monochromatic',
        'analogous', 'complementary', 'split_comp', 'clashing'
    """
    chromatic = [(h, s, l) for h, s, l in hsl_list if _is_chromatic(h, s, l)]

    if len(chromatic) == 0:
        return "all_neutral"

    if len(chromatic) == 1:
        return "neutral_accent"

    hues = [h for h, s, l in chromatic]

    if len(hues) == 2:
        d = _hue_distance(hues[0], hues[1])
        # _hue_distance returns 0–180, so 150+ already captures the
        # complementary (opposite-hue) range; 70–150 falls through to clashing.
        if d < 25:
            return "monochromatic"
        elif d < 70:
            return "analogous"
        elif d >= 150:
            return "complementary"
        else:
            return "clashing"

    # Three or more chromatic colors
    diffs = [_hue_distance(hues[i], hues[j]) for i, j in combinations(range(len(hues)), 2)]
    max_diff = max(diffs)
    avg_diff = sum(diffs) / len(diffs)

    if max_diff < 30:
        return "monochromatic"
    elif max_diff < 75:
        return "analogous"
    elif avg_diff > 85:
        return "clashing"
    else:
        return "split_comp"


# ── Main scorer ───────────────────────────────────────────────────────────────

_CATEGORY_INFO = {
    "all_neutral": (76, "Neutral-only palette — clean, effortless, and always in style."),
    "neutral_accent": (88, "A neutral base with one bold accent — a timeless fashion formula."),
    "monochromatic": (85, "Monochromatic palette — sophisticated and perfectly cohesive."),
    "analogous": (80, "Analogous colors — naturally harmonious and easy to wear together."),
    "complementary": (73, "Complementary colors — bold contrast that makes a statement."),
    "split_comp": (63, "Multi-color mix — complex palette that works best with careful styling."),
    "clashing": (44, "High-contrast hues may clash — a neutral anchor piece could help."),
}


def score_outfit(colors):
    """
    Compute an outfit harmony score and styling feedback.

    Parameters
    ----------
    colors : list[tuple(int, int, int)]
        Dominant RGB colors, one per detected clothing item.

    Returns
    -------
    dict with keys:
        "score"    : int, clamped 0-100
        "feedback" : list[str], short human-readable style notes
        "category" : str, palette type label
    """
    if not colors:
        return {
            "score": 0,
            "category": "none",
            "feedback": ["No clothing colors detected to analyze."],
        }

    if len(colors) == 1:
        name = get_color_name(colors[0])
        return {
            "score": 70,
            "category": "single",
            "feedback": [
                f"Only one item detected ({name}).",
                "Upload a full-outfit photo with at least two visible garments for a meaningful score.",
            ],
        }

    hsl_list = [_rgb_to_hsl(c) for c in colors]
    category = _classify_palette(hsl_list)
    base_score, primary_note = _CATEGORY_INFO.get(category, (65, "Mixed palette."))

    feedback = [primary_note]
    score = base_score

    # Count chromatic vs neutral pieces
    chromatic_count = sum(1 for h, s, l in hsl_list if _is_chromatic(h, s, l))

    # Penalize too many loud colors simultaneously
    if chromatic_count >= 4:
        score -= 14
        feedback.append("Four or more bold colors at once is very challenging — try capping at two.")
    elif chromatic_count == 3:
        score -= 6
        feedback.append("Three bold colors is ambitious; adding a neutral can tie it together.")

    # Bonus for a tight, focused palette
    names = [get_color_name(c) for c in colors]
    if len(set(names)) <= 2:
        score += 4
        feedback.append("Tight color palette — clean and cohesive.")

    # Lightness balance: penalize all-dark or all-light outfits
    lightness_vals = [l for _, _, l in hsl_list]
    avg_l = sum(lightness_vals) / len(lightness_vals)
    if avg_l < 22:
        score -= 5
        feedback.append("Very dark palette overall — a lighter accent could add dimension.")
    elif avg_l > 82:
        score -= 4
        feedback.append("Very light palette overall — a deeper shade could ground the look.")

    # Saturation coherence bonus: all items at a similar saturation level reads as intentional
    sat_vals = [s for _, s, _ in hsl_list]
    sat_range = max(sat_vals) - min(sat_vals)
    if sat_range < 20 and category not in ("clashing",):
        score += 3
        feedback.append("Consistent saturation level — the outfit feels intentional.")

    score = max(0, min(100, score))
    return {"score": score, "category": category, "feedback": feedback}
