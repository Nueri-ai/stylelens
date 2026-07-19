"""
config.py
---------
Central configuration for StyleLens. Values can be overridden with
environment variables (prefix STYLELENS_) so deployments don't require
code edits.
"""

import os

# ── Model / detection ─────────────────────────────────────────────────────────

MODEL_PATH = os.environ.get("STYLELENS_MODEL_PATH", os.path.join("models", "best.pt"))
# Note: tuned for the current lightly-trained weights. After a longer
# training run, raise this (0.3-0.4) to cut false positives.
DEFAULT_CONF = float(os.environ.get("STYLELENS_CONF", "0.15"))
DEFAULT_IOU = float(os.environ.get("STYLELENS_IOU", "0.45"))
# Cross-class duplicate suppression: two boxes of different classes covering
# the same garment (e.g. "midi-dress" + "long-dress") above this IoU are
# deduplicated, keeping the higher-confidence one.
CROSS_CLASS_IOU = float(os.environ.get("STYLELENS_CROSS_CLASS_IOU", "0.60"))
# Inference image size — should match training imgsz.
IMG_SIZE = int(os.environ.get("STYLELENS_IMGSZ", "640"))

# ── Color extraction ──────────────────────────────────────────────────────────

# Small inward crop before segmentation; GrabCut handles the rest.
CROP_MARGIN = float(os.environ.get("STYLELENS_CROP_MARGIN", "0.04"))

# ── AI suggestions (Claude) ───────────────────────────────────────────────────

CLAUDE_MODEL = os.environ.get("STYLELENS_CLAUDE_MODEL", "claude-sonnet-4-6")
CLAUDE_TIMEOUT_S = float(os.environ.get("STYLELENS_CLAUDE_TIMEOUT", "60"))
CLAUDE_MAX_RETRIES = int(os.environ.get("STYLELENS_CLAUDE_RETRIES", "2"))

# ── Output ────────────────────────────────────────────────────────────────────

OUTPUT_DIR = os.environ.get("STYLELENS_OUTPUT_DIR", os.path.join("examples", "output"))
