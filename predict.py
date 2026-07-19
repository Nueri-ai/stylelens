"""
predict.py
----------
Run YOLO detection on a single image, extract per-item colors, and
(optionally) save an annotated output image.

This module exposes reusable functions used by both the CLI below and
the Streamlit app (app.py):

    load_model(model_path)        -> YOLO model
    analyze_image(model, image)   -> (detections, annotated_image)

Run from the command line:

    python predict.py --image path/to/photo.jpg

The annotated result is saved into examples/output/.
"""

import argparse
import logging
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from color_analysis import extract_color_profile, get_color_name, rgb_to_hex
from config import (
    CROP_MARGIN,
    CROSS_CLASS_IOU,
    DEFAULT_CONF,
    DEFAULT_IOU,
    IMG_SIZE,
    MODEL_PATH,
    OUTPUT_DIR,
)
from utils import crop_box, draw_boxes, load_image_rgb

logger = logging.getLogger(__name__)

# Kept for backwards compatibility with older imports.
DEFAULT_MODEL_PATH = MODEL_PATH


def load_model(model_path: str = MODEL_PATH):
    """
    Load an Ultralytics YOLO model from disk.

    Raises
    ------
    FileNotFoundError if the model file does not exist.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"YOLO model not found at '{model_path}'. "
            "Train a model with train.py or place a trained 'best.pt' there."
        )

    # Imported lazily so the rest of the module works without ultralytics.
    from ultralytics import YOLO

    return YOLO(model_path)


def _iou(box_a: List[float], box_b: List[float]) -> float:
    """Intersection-over-union of two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def _suppress_cross_class_duplicates(
    raw: List[Dict], iou_threshold: float = CROSS_CLASS_IOU
) -> List[Dict]:
    """
    YOLO's NMS is per-class, so one garment can yield two boxes with
    different labels (e.g. "midi-dress" and "long-dress"). Keep only the
    higher-confidence box when two boxes of any class overlap heavily.
    """
    kept: List[Dict] = []
    for det in sorted(raw, key=lambda d: d["confidence"], reverse=True):
        if all(_iou(det["box"], k["box"]) < iou_threshold for k in kept):
            kept.append(det)
        else:
            logger.debug("Suppressed duplicate box: %s (%.2f)",
                         det["label"], det["confidence"])
    return kept


def analyze_image(
    model,
    image_rgb: np.ndarray,
    conf: float = DEFAULT_CONF,
) -> Tuple[List[Dict], np.ndarray]:
    """
    Detect clothing items and compute the color profile of each.

    Parameters
    ----------
    model : loaded YOLO model
    image_rgb : np.ndarray, RGB image
    conf : float, confidence threshold

    Returns
    -------
    detections : list of dicts, each with:
        "label", "confidence", "box", "rgb", "hex", "color_name",
        "secondary_rgb", "secondary_hex", "secondary_color_name",
        "is_patterned"
    annotated : np.ndarray, RGB image with boxes drawn
    """
    results = model.predict(
        source=image_rgb,
        conf=conf,
        iou=DEFAULT_IOU,
        imgsz=IMG_SIZE,
        verbose=False,
    )
    raw: List[Dict] = []

    if results:
        result = results[0]
        names = result.names  # class index -> class name mapping

        for box in result.boxes:
            xyxy = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            raw.append(
                {
                    "label": names.get(cls_id, str(cls_id)),
                    "confidence": confidence,
                    "box": xyxy,
                }
            )

    detections: List[Dict] = []
    for det in _suppress_cross_class_duplicates(raw):
        crop = crop_box(image_rgb, det["box"], margin=CROP_MARGIN)
        profile = extract_color_profile(crop) if crop is not None else None

        primary = profile["primary"] if profile else None
        secondary = profile["secondary"] if profile else None

        det.update(
            {
                "rgb": primary,
                "hex": rgb_to_hex(primary),
                "color_name": get_color_name(primary),
                "secondary_rgb": secondary,
                "secondary_hex": rgb_to_hex(secondary) if secondary else None,
                "secondary_color_name": get_color_name(secondary) if secondary else None,
                "is_patterned": bool(profile and profile["is_patterned"]),
            }
        )
        detections.append(det)

    annotated = draw_boxes(image_rgb, detections)
    return detections, annotated


def main() -> None:
    parser = argparse.ArgumentParser(description="StyleLens single-image prediction")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--model", default=MODEL_PATH, help="Path to YOLO .pt")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Confidence threshold")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    model = load_model(args.model)
    image_rgb = load_image_rgb(args.image)
    detections, annotated = analyze_image(model, image_rgb, conf=args.conf)

    print(f"Detected {len(detections)} item(s):")
    for det in detections:
        pattern = ""
        if det["is_patterned"]:
            pattern = f"  [patterned, 2nd: {det['secondary_color_name']} {det['secondary_hex']}]"
        print(f"  - {det['label']:<12} {det['color_name']:<9} {det['hex']} "
              f"(conf {det['confidence']:.2f}){pattern}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.image))[0]
    out_path = os.path.join(OUTPUT_DIR, f"{base}_annotated.jpg")
    Image.fromarray(annotated).save(out_path)
    print(f"Saved annotated image to {out_path}")


if __name__ == "__main__":
    main()
