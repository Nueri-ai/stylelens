"""
color_analysis.py
-----------------
Color analysis helpers for StyleLens.

Turns a garment crop into a representative color profile (primary +
optional secondary color), then maps colors to human-readable fashion
names and hex strings.

Key design decisions:
- GrabCut foreground segmentation isolates garment pixels from skin
  and background inside each bounding box, with a center-ellipse fallback
  when segmentation is unreliable. This is the single biggest accuracy win
  over raw box crops.
- K-means runs in CIELAB space (perceptually uniform) rather than RGB.
  Equal Euclidean distances in LAB correspond to roughly equal perceived
  color differences, which gives meaningfully better cluster centers and
  color naming than RGB.
- Shadow/glare pixels are filtered adaptively: extreme-lightness pixels
  are dropped only when they are a minority, so genuinely black or white
  garments keep their true color instead of being biased toward midtones.
- Patterned garments are detected: when a second color cluster is both
  large and perceptually distinct, it is reported as a secondary color
  rather than silently discarded.
- Color naming uses Delta-E distance (Euclidean in LAB).
- The color vocabulary covers 26 fashion-relevant names so outputs like
  "navy", "burgundy", "camel", and "olive" are possible.
"""

from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from skimage.color import lab2rgb, rgb2lab
from sklearn.cluster import KMeans

RGB = Tuple[int, int, int]

# ── VARIABLES ──────────────────────────────────────────────────────────────────

_MAX_SEG_DIM = 220        # crops are downscaled to this max side for GrabCut
_MAX_KMEANS_PIXELS = 6000  # pixel subsample cap for clustering speed
_SECONDARY_MIN_SHARE = 0.22   # min cluster share to qualify as secondary color
_SECONDARY_MIN_DELTA_E = 18.0  # min perceptual distance from primary
_SHADOW_L_MAX = 6.0        # LAB L below this = deep shadow
_GLARE_L_MIN = 97.0        # LAB L above this = specular glare
_FILTER_KEEP_MIN = 0.35    # only filter shadows/glare if ≥ this fraction remains

# ── Color vocabulary ──────────────────────────────────────────────────────────
# Each entry is an approximate RGB value; internally we convert to LAB for
# distance comparisons so naming is perceptually meaningful.

NAMED_COLORS = {
    "black":     (10,  10,  10),
    "charcoal":  (55,  55,  60),
    "white":     (245, 245, 245),
    "cream":     (255, 253, 230),
    "gray":      (130, 130, 130),
    "silver":    (192, 192, 200),
    "red":       (200, 30,  30),
    "burgundy":  (128, 0,   32),
    "coral":     (240, 100, 80),
    "orange":    (230, 130, 30),
    "mustard":   (205, 170, 40),
    "yellow":    (235, 215, 50),
    "olive":     (110, 120, 30),
    "green":     (50,  160, 70),
    "teal":      (20,  130, 130),
    "navy":      (20,  30,  100),
    "blue":      (40,  90,  200),
    "sky":       (100, 170, 230),
    "lavender":  (180, 150, 220),
    "purple":    (130, 60,  170),
    "pink":      (235, 130, 170),
    "blush":     (245, 195, 195),
    "brown":     (120, 75,  45),
    "camel":     (190, 150, 100),
    "beige":     (225, 210, 175),
    "khaki":     (180, 170, 120),
}

# Pre-compute LAB representations of every reference color once at import.
_NAMED_COLORS_LAB = {
    name: rgb2lab(np.array(rgb, dtype=np.float32).reshape(1, 1, 3) / 255.0).reshape(3)
    for name, rgb in NAMED_COLORS.items()
}

NEUTRAL_COLORS = {
    "black", "charcoal", "white", "cream", "gray", "silver",
    "beige", "brown", "camel", "khaki",
}


# ── Garment segmentation ──────────────────────────────────────────────────────

def _center_ellipse_mask(h: int, w: int) -> np.ndarray:
    """Fallback mask: an ellipse covering the central ~70% of the crop."""
    mask = np.zeros((h, w), dtype=bool)
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    ry, rx = h * 0.42, w * 0.42
    mask[((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0] = True
    return mask


def _garment_mask(crop_rgb: np.ndarray) -> np.ndarray:
    """
    Boolean foreground mask for a garment crop.

    Uses GrabCut initialized with a slightly-inset rectangle: the YOLO box
    edges are assumed background-ish, the interior probable-foreground.
    Falls back to a center ellipse when GrabCut output is degenerate
    (almost nothing or almost everything marked foreground).
    """
    h, w = crop_rgb.shape[:2]
    if h < 24 or w < 24:
        return np.ones((h, w), dtype=bool)

    # Downscale for speed; the mask is computed at low res then upscaled.
    scale = min(1.0, _MAX_SEG_DIM / max(h, w))
    sh, sw = max(24, int(h * scale)), max(24, int(w * scale))
    small = cv2.resize(crop_rgb, (sw, sh), interpolation=cv2.INTER_AREA)

    gc_mask = np.zeros((sh, sw), dtype=np.uint8)
    inset_x, inset_y = max(2, int(sw * 0.06)), max(2, int(sh * 0.06))
    rect = (inset_x, inset_y, sw - 2 * inset_x, sh - 2 * inset_y)

    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(small, gc_mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        fg_small = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
    except cv2.error:
        fg_small = np.zeros((sh, sw), dtype=bool)

    fg_frac = fg_small.mean()
    if fg_frac < 0.15 or fg_frac > 0.98:
        # Segmentation failed or did nothing useful — fall back.
        fg_small = _center_ellipse_mask(sh, sw)

    if (sh, sw) != (h, w):
        fg = cv2.resize(fg_small.astype(np.uint8), (w, h),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
    else:
        fg = fg_small
    return fg


# ── Color profile extraction ──────────────────────────────────────────────────

def _filter_shadow_glare(lab_pixels: np.ndarray) -> np.ndarray:
    """
    Drop deep-shadow and glare pixels — but only when they are a minority.

    A black coat is mostly L<10 pixels; filtering those out would replace
    its true color with whatever midtone noise remains. So we only filter
    when at least _FILTER_KEEP_MIN of pixels survive.
    """
    L = lab_pixels[:, 0]
    keep = (L > _SHADOW_L_MAX) & (L < _GLARE_L_MIN)
    if keep.mean() >= _FILTER_KEEP_MIN and keep.sum() >= 10:
        return lab_pixels[keep]
    return lab_pixels


def _lab_to_rgb_tuple(lab: np.ndarray) -> RGB:
    rgb = lab2rgb(lab.reshape(1, 1, 3)).reshape(3) * 255
    return tuple(int(round(float(v))) for v in np.clip(rgb, 0, 255))


def extract_color_profile(image_crop: Optional[np.ndarray],
                          k: int = 4,
                          segment: bool = True) -> Optional[Dict]:
    """
    Extract a color profile from a garment crop.

    Pipeline: GrabCut garment mask → adaptive shadow/glare filter →
    K-means in LAB → primary + (optional) secondary cluster.

    Parameters
    ----------
    image_crop : np.ndarray
        Garment region in RGB format, shape (H, W, 3).
    k : int
        Number of K-means clusters.
    segment : bool
        Run GrabCut segmentation (disable for tests / speed).

    Returns
    -------
    dict or None, with keys:
        "primary"         : (R, G, B) dominant garment color
        "primary_share"   : float 0-1, weight of the dominant cluster
        "secondary"       : (R, G, B) or None — second color on patterned items
        "secondary_share" : float 0-1
        "is_patterned"    : bool, True when two distinct large clusters exist
    """
    if image_crop is None or image_crop.size == 0:
        return None
    if image_crop.ndim != 3 or image_crop.shape[2] != 3:
        return None

    crop = np.ascontiguousarray(image_crop[..., :3]).astype(np.uint8)

    if segment:
        mask = _garment_mask(crop)
        pixels = crop[mask]
        if len(pixels) < 30:  # degenerate mask — use everything
            pixels = crop.reshape(-1, 3)
    else:
        pixels = crop.reshape(-1, 3)

    if len(pixels) == 0:
        return None

    # Subsample for clustering speed. Picking 1 among 6000 pixels.
    if len(pixels) > _MAX_KMEANS_PIXELS:
        idx = np.random.default_rng(42).choice(
            len(pixels), _MAX_KMEANS_PIXELS, replace=False)
        pixels = pixels[idx]

    lab_pixels = rgb2lab(
        (pixels.astype(np.float32) / 255.0).reshape(1, -1, 3)
    ).reshape(-1, 3)
    lab_pixels = _filter_shadow_glare(lab_pixels)  # remove very dark

    # Cap clusters at the number of distinct colors to avoid degenerate fits.
    n_unique = len(np.unique(lab_pixels, axis=0))
    n_clusters = int(min(k, n_unique))
    if n_clusters < 1:
        return None
# K-Means for color
    kmeans = KMeans(n_clusters=n_clusters, n_init=4, random_state=42)
    labels = kmeans.fit_predict(lab_pixels)

    counts = np.bincount(labels, minlength=n_clusters)
    shares = counts / counts.sum()
    order = np.argsort(shares)[::-1]

    primary_lab = kmeans.cluster_centers_[order[0]]
    primary = _lab_to_rgb_tuple(primary_lab)
    primary_share = float(shares[order[0]])

    secondary, secondary_share = None, 0.0
    for j in order[1:]:
        if shares[j] < _SECONDARY_MIN_SHARE:
            break
        cand_lab = kmeans.cluster_centers_[j]
        if float(np.linalg.norm(cand_lab - primary_lab)) >= _SECONDARY_MIN_DELTA_E:
            secondary = _lab_to_rgb_tuple(cand_lab)
            secondary_share = float(shares[j])
            break

    # A garment is "patterned" exactly when a qualifying secondary color
    # exists. The secondary already had to clear both a minimum cluster
    # share (_SECONDARY_MIN_SHARE) and a perceptual-distance bar
    # (_SECONDARY_MIN_DELTA_E), so no second, looser threshold is needed.
    return {
        "primary": primary,
        "primary_share": primary_share,
        "secondary": secondary,
        "secondary_share": secondary_share,
        "is_patterned": secondary is not None,
    }


def extract_dominant_color(image_crop: Optional[np.ndarray],
                           k: int = 4,
                           segment: bool = True) -> Optional[RGB]:
    """
    Extract the single dominant RGB color from a crop.

    Backwards-compatible wrapper around extract_color_profile().
    """
    profile = extract_color_profile(image_crop, k=k, segment=segment)
    return profile["primary"] if profile else None


# ── Color name and hex ────────────────────────────────────────────────────────

def rgb_to_hex(rgb: Optional[RGB]) -> str:
    """Convert an (R, G, B) tuple to a #RRGGBB hex string."""
    if rgb is None:
        return "#000000"
    r, g, b = rgb
    return "#{:02X}{:02X}{:02X}".format(int(r), int(g), int(b))


def get_color_name(rgb: Optional[RGB]) -> str:
    """
    Return the closest fashion color name using Delta-E (LAB) distance.

    LAB-space distance is perceptually meaningful: equal distances
    correspond to roughly equal perceived color differences.
    """
    if rgb is None:
        return "unknown"

    query_lab = rgb2lab(
        np.array(rgb, dtype=np.float32).reshape(1, 1, 3) / 255.0
    ).reshape(3)

    best_name, best_dist = "unknown", float("inf")
    for name, ref_lab in _NAMED_COLORS_LAB.items():
        dist = float(np.linalg.norm(query_lab - ref_lab))
        if dist < best_dist:
            best_dist = dist
            best_name = name

    return best_name


def is_neutral(color_name: str) -> bool:
    """Return True if the given color name is considered neutral."""
    return color_name in NEUTRAL_COLORS


def color_distance(rgb_a: RGB, rgb_b: RGB) -> float:
    """
    Perceptual color distance (Delta-E) between two RGB colors.

    Computed as Euclidean distance in CIELAB space. A value of ~2.3
    is the threshold for just-noticeable differences; values above
    ~50 represent very distinct colors.
    """
    def to_lab(rgb):
        return rgb2lab(
            np.array(rgb, dtype=np.float32).reshape(1, 1, 3) / 255.0
        ).reshape(3)

    return float(np.linalg.norm(to_lab(rgb_a) - to_lab(rgb_b)))
