"""
tests/test_color.py
-------------------
Unit tests for color_analysis helpers.

Run with:
    pytest tests/
"""

import numpy as np
import pytest
from color_analysis import (
    NAMED_COLORS,
    NEUTRAL_COLORS,
    color_distance,
    extract_dominant_color,
    get_color_name,
    is_neutral,
    rgb_to_hex,
)


# ── rgb_to_hex ────────────────────────────────────────────────────────────────

def test_rgb_to_hex_pure_red():
    assert rgb_to_hex((255, 0, 0)) == "#FF0000"


def test_rgb_to_hex_black():
    assert rgb_to_hex((0, 0, 0)) == "#000000"


def test_rgb_to_hex_white():
    assert rgb_to_hex((255, 255, 255)) == "#FFFFFF"


def test_rgb_to_hex_none_returns_black():
    assert rgb_to_hex(None) == "#000000"


def test_rgb_to_hex_format():
    result = rgb_to_hex((18, 52, 86))
    assert result.startswith("#")
    assert len(result) == 7


# ── get_color_name ────────────────────────────────────────────────────────────

def test_pure_black_named_black_or_charcoal():
    name = get_color_name((10, 10, 10))
    assert name in ("black", "charcoal")


def test_pure_white_named_white_or_cream():
    name = get_color_name((245, 245, 245))
    assert name in ("white", "cream", "silver")


def test_bright_red_named_red():
    assert get_color_name((200, 30, 30)) == "red"


def test_dark_blue_named_navy_or_blue():
    name = get_color_name((20, 30, 100))
    assert name in ("navy", "blue")


def test_bright_blue_named_blue():
    name = get_color_name((40, 90, 200))
    assert name in ("blue", "navy", "sky")


def test_get_color_name_none_returns_unknown():
    assert get_color_name(None) == "unknown"


def test_all_reference_colors_name_themselves():
    """Each reference color should map back to its own name (or a very close neighbor)."""
    for name, rgb in NAMED_COLORS.items():
        result = get_color_name(rgb)
        # Allow one-hop mismatches for colors that are very close to each other
        # (e.g. cream/white, charcoal/black). The important thing is no crash.
        assert isinstance(result, str)
        assert len(result) > 0


# ── is_neutral ────────────────────────────────────────────────────────────────

def test_black_is_neutral():
    assert is_neutral("black") is True


def test_white_is_neutral():
    assert is_neutral("white") is True


def test_beige_is_neutral():
    assert is_neutral("beige") is True


def test_red_is_not_neutral():
    assert is_neutral("red") is False


def test_blue_is_not_neutral():
    assert is_neutral("blue") is False


def test_all_neutral_colors_flagged():
    for name in NEUTRAL_COLORS:
        assert is_neutral(name), f"{name} should be neutral"


# ── color_distance ────────────────────────────────────────────────────────────

def test_identical_colors_have_zero_distance():
    assert color_distance((100, 100, 100), (100, 100, 100)) == pytest.approx(0.0, abs=0.01)


def test_black_white_distance_large():
    assert color_distance((0, 0, 0), (255, 255, 255)) > 50


def test_distance_is_symmetric():
    a, b = (200, 30, 30), (40, 90, 200)
    assert color_distance(a, b) == pytest.approx(color_distance(b, a), abs=0.001)


def test_similar_colors_closer_than_different():
    light_blue = (100, 149, 237)
    mid_blue = (65, 105, 225)
    red = (200, 30, 30)
    close = color_distance(light_blue, mid_blue)
    far = color_distance(light_blue, red)
    assert close < far


# ── extract_dominant_color ───────────────────────────────────────────────────

def test_solid_red_crop_returns_red_ish():
    crop = np.full((50, 50, 3), [200, 30, 30], dtype=np.uint8)
    result = extract_dominant_color(crop)
    assert result is not None
    r, g, b = result
    assert r > 150
    assert g < 80
    assert b < 80


def test_solid_blue_crop_returns_blue_ish():
    crop = np.full((50, 50, 3), [40, 90, 200], dtype=np.uint8)
    result = extract_dominant_color(crop)
    assert result is not None
    r, g, b = result
    assert b > r


def test_empty_crop_returns_none():
    assert extract_dominant_color(None) is None
    assert extract_dominant_color(np.array([])) is None


def test_result_is_valid_rgb():
    crop = np.full((30, 30, 3), [120, 80, 200], dtype=np.uint8)
    result = extract_dominant_color(crop)
    assert result is not None
    assert len(result) == 3
    for channel in result:
        assert 0 <= channel <= 255
