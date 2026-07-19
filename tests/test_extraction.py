"""
tests/test_extraction.py
------------------------
Tests for segmentation-aware color extraction, pattern detection,
crop utilities, and cross-class duplicate suppression.

Run with:
    pytest tests/
"""

import numpy as np
import pytest

from color_analysis import extract_color_profile, extract_dominant_color, get_color_name
from predict import _iou, _suppress_cross_class_duplicates
from utils import crop_box, format_results


# ── extract_color_profile ─────────────────────────────────────────────────────

def test_profile_none_input():
    assert extract_color_profile(None) is None
    assert extract_color_profile(np.array([])) is None


def test_profile_solid_color_no_pattern():
    crop = np.full((60, 60, 3), [40, 90, 200], dtype=np.uint8)
    profile = extract_color_profile(crop, segment=False)
    assert profile is not None
    assert profile["is_patterned"] is False
    assert profile["secondary"] is None
    r, g, b = profile["primary"]
    assert b > r


def test_profile_striped_detects_secondary():
    stripes = np.zeros((90, 90, 3), dtype=np.uint8)
    for i in range(0, 90, 18):
        stripes[i:i + 9] = (200, 30, 30)
        stripes[i + 9:i + 18] = (240, 240, 240)
    profile = extract_color_profile(stripes, segment=False)
    assert profile["secondary"] is not None
    assert profile["is_patterned"] is True
    names = {get_color_name(profile["primary"]), get_color_name(profile["secondary"])}
    assert "red" in names


def test_segmentation_rejects_background():
    """Garment color must win even when background is the larger region."""
    img = np.full((120, 100, 3), 245, dtype=np.uint8)  # white background
    img[15:105, 15:85] = (190, 35, 35)                 # red garment
    color = extract_dominant_color(img)
    assert get_color_name(color) == "red"


def test_true_black_garment_not_filtered():
    """The shadow filter must not bias genuinely black garments."""
    rng = np.random.default_rng(0)
    black = rng.normal(12, 4, (80, 80, 3)).clip(0, 255).astype(np.uint8)
    color = extract_dominant_color(black, segment=False)
    assert get_color_name(color) in ("black", "charcoal")


def test_true_white_garment_not_filtered():
    rng = np.random.default_rng(0)
    white = rng.normal(246, 3, (80, 80, 3)).clip(0, 255).astype(np.uint8)
    color = extract_dominant_color(white, segment=False)
    assert get_color_name(color) in ("white", "cream", "silver")


def test_tiny_crop_does_not_crash():
    tiny = np.full((5, 5, 3), [100, 100, 100], dtype=np.uint8)
    profile = extract_color_profile(tiny)
    assert profile is not None
    assert len(profile["primary"]) == 3


# ── crop_box ──────────────────────────────────────────────────────────────────

def test_crop_box_basic():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = crop_box(img, (10, 10, 90, 90), margin=0.1)
    assert crop is not None
    assert crop.shape[0] < 80 and crop.shape[1] < 80  # margin applied


def test_crop_box_out_of_bounds_clamped():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    crop = crop_box(img, (-20, -20, 200, 200), margin=0.0)
    assert crop is not None


def test_crop_box_degenerate_returns_none():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    assert crop_box(img, (30, 30, 30, 30)) is None


# ── duplicate suppression ─────────────────────────────────────────────────────

def test_iou_identical_boxes():
    box = [0, 0, 10, 10]
    assert _iou(box, box) == pytest.approx(1.0)


def test_iou_disjoint_boxes():
    assert _iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_cross_class_duplicate_removed():
    dets = [
        {"label": "midi-dress", "confidence": 0.8, "box": [10, 10, 100, 200]},
        {"label": "long-dress", "confidence": 0.5, "box": [12, 12, 102, 198]},
    ]
    kept = _suppress_cross_class_duplicates(dets)
    assert len(kept) == 1
    assert kept[0]["label"] == "midi-dress"  # higher confidence wins


def test_distinct_items_both_kept():
    dets = [
        {"label": "shirt", "confidence": 0.8, "box": [10, 10, 100, 100]},
        {"label": "pants", "confidence": 0.7, "box": [10, 110, 100, 250]},
    ]
    kept = _suppress_cross_class_duplicates(dets)
    assert len(kept) == 2


# ── format_results ────────────────────────────────────────────────────────────

def test_format_results_carries_pattern_fields():
    dets = [{
        "label": "shirt", "confidence": 0.91, "box": [0, 0, 1, 1],
        "rgb": (200, 30, 30), "hex": "#C81E1E", "color_name": "red",
        "secondary_rgb": (240, 240, 240), "secondary_hex": "#F0F0F0",
        "secondary_color_name": "white", "is_patterned": True,
    }]
    rows = format_results(dets)
    assert rows[0]["is_patterned"] is True
    assert rows[0]["secondary_color_name"] == "white"
    assert rows[0]["confidence"] == 0.91
