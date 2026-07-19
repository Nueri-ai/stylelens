"""
utils.py
--------
Small, reusable helper functions for StyleLens:
- loading images
- cropping bounding boxes
- drawing bounding boxes
- formatting detection results into a clean list

All images are handled in RGB order (not BGR) to stay consistent with
PIL / Streamlit / Matplotlib. OpenCV is only used for drawing.
"""

import cv2
import numpy as np
from PIL import Image


def load_image_rgb(path):
    """Load an image from disk as an RGB numpy array."""
    image = Image.open(path).convert("RGB")
    return np.array(image)


def pil_to_rgb_array(pil_image):
    """Convert a PIL image (any mode) to an RGB numpy array."""
    return np.array(pil_image.convert("RGB"))


def crop_box(image, box, margin=0.12):
    """
    Crop a bounding box region from an RGB image, shrinking inward by
    `margin` on each side to avoid picking up background, skin, or
    adjacent garment pixels that contaminate the dominant color.

    Parameters
    ----------
    image  : np.ndarray, shape (H, W, 3)
    box    : (x1, y1, x2, y2) in pixel coordinates.
    margin : float, fraction of box width/height to strip from each edge.

    Returns
    -------
    np.ndarray crop, or None if the box is invalid / empty after clipping.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box

    bw = x2 - x1
    bh = y2 - y1

    # Shrink inward by `margin` on each side.
    x1 = x1 + bw * margin
    y1 = y1 + bh * margin
    x2 = x2 - bw * margin
    y2 = y2 - bh * margin

    # Clamp to image bounds.
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w))
    y2 = max(0, min(int(y2), h))

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2]


def draw_boxes(image, detections):
    """
    Draw bounding boxes and labels on a copy of the image.

    Parameters
    ----------
    image : np.ndarray RGB
    detections : list of dicts with keys "box", "label", "confidence".

    Returns
    -------
    np.ndarray RGB image with boxes drawn.
    """
    annotated = image.copy()

    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det["box"])
        label = det.get("label", "item")
        conf = det.get("confidence", 0.0)
        text = f"{label} {conf:.2f}"

        # Box (green) and label background for readability.
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 200, 0), -1)
        cv2.putText(
            annotated,
            text,
            (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated


def format_results(detections):
    """
    Turn raw detection dicts into clean rows for display / tables.

    Each input detection is expected to already contain color info
    (added during prediction): "label", "confidence", "rgb", "hex",
    "color_name".
    """
    rows = []
    for det in detections:
        rows.append(
            {
                "item": det.get("label", "item"),
                "confidence": round(float(det.get("confidence", 0.0)), 2),
                "color_name": det.get("color_name", "unknown"),
                "hex": det.get("hex", "#000000"),
                "rgb": det.get("rgb"),
                "secondary_rgb": det.get("secondary_rgb"),
                "secondary_hex": det.get("secondary_hex"),
                "secondary_color_name": det.get("secondary_color_name"),
                "is_patterned": bool(det.get("is_patterned", False)),
            }
        )
    return rows
