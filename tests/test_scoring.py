"""
tests/test_scoring.py
---------------------
Unit tests for the outfit harmony scorer.

Run with:
    pytest tests/
"""

import pytest
from scoring import score_outfit


# ── Edge cases ────────────────────────────────────────────────────────────────

def test_empty_input_returns_zero():
    result = score_outfit([])
    assert result["score"] == 0
    assert result["category"] == "none"


def test_single_item_returns_70():
    result = score_outfit([(0, 0, 0)])
    assert result["score"] == 70
    assert result["category"] == "single"


def test_single_item_includes_color_name_in_feedback():
    result = score_outfit([(240, 240, 240)])
    assert any("white" in note.lower() or "cream" in note.lower() or "silver" in note.lower()
               for note in result["feedback"])


# ── Score clamping ────────────────────────────────────────────────────────────

def test_score_always_clamped_0_to_100():
    # Many loud colors — could overflow downward.
    loud = [(200, 30, 30), (40, 90, 200), (50, 160, 70),
            (235, 215, 50), (130, 60, 170)]
    result = score_outfit(loud)
    assert 0 <= result["score"] <= 100


# ── Palette categories ────────────────────────────────────────────────────────

def test_all_neutral_category():
    black = (10, 10, 10)
    gray = (130, 130, 130)
    result = score_outfit([black, gray])
    assert result["category"] == "all_neutral"


def test_neutral_accent_category():
    black = (10, 10, 10)
    blue = (40, 90, 200)
    result = score_outfit([black, blue])
    assert result["category"] == "neutral_accent"


def test_clashing_gives_low_score():
    red = (200, 30, 30)
    blue = (40, 90, 200)
    result = score_outfit([red, blue])
    assert result["score"] < 60
    assert result["category"] == "clashing"


def test_neutral_accent_gives_high_score():
    black = (10, 10, 10)
    blue = (40, 90, 200)
    result = score_outfit([black, blue])
    assert result["score"] >= 80


def test_monochromatic_gives_high_score():
    # Two close shades of blue
    light_blue = (100, 149, 237)
    mid_blue = (65, 105, 225)
    result = score_outfit([light_blue, mid_blue])
    assert result["score"] >= 75
    assert result["category"] in ("monochromatic", "analogous")


# ── Score ordering ────────────────────────────────────────────────────────────

def test_neutral_accent_scores_higher_than_all_neutral():
    black = (10, 10, 10)
    gray = (130, 130, 130)
    blue = (40, 90, 200)
    neutral_score = score_outfit([black, gray])["score"]
    accent_score = score_outfit([black, blue])["score"]
    assert accent_score >= neutral_score


def test_clashing_scores_lower_than_analogous():
    # Analogous: blue + sky blue
    blue = (40, 90, 200)
    sky = (100, 170, 230)
    # Clashing: red + blue
    red = (200, 30, 30)
    analogous_score = score_outfit([blue, sky])["score"]
    clashing_score = score_outfit([red, blue])["score"]
    assert analogous_score > clashing_score


# ── Feedback ─────────────────────────────────────────────────────────────────

def test_feedback_is_non_empty_list():
    result = score_outfit([(200, 30, 30), (40, 90, 200)])
    assert isinstance(result["feedback"], list)
    assert len(result["feedback"]) >= 1


def test_too_many_colors_triggers_penalty_feedback():
    many = [(200, 30, 30), (40, 90, 200), (50, 160, 70),
            (235, 215, 50), (130, 60, 170)]
    result = score_outfit(many)
    combined = " ".join(result["feedback"]).lower()
    assert "bold" in combined or "strong" in combined or "colors" in combined
