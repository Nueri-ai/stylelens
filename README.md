# StyleLens: YOLO-Based Outfit Detection and Color Harmony Analyzer

StyleLens is a computer vision app that detects clothing items in an outfit
photo, extracts the dominant color of each item, and estimates how well the
colors work together. It produces a simple **color harmony score (0–100)**
and short, transparent styling feedback.

> **What StyleLens analyzes:** clothing items, their colors, and how those
> colors combine.
> **What StyleLens does NOT do:** it does not judge the person, their body,
> beauty, gender, race, weight, or attractiveness. It looks only at clothes
> and color.

---

## 1. Project overview

Pick an outfit photo, and StyleLens will:

1. Detect clothing items with a trained YOLO model.
2. Draw bounding boxes around each detected item.
3. Crop each item and find its dominant color using K-means clustering.
4. Build an overall outfit color palette.
5. Compute a rule-based color harmony score.
6. Give simple, honest feedback about the color combination.

## 2. Why this project matters

Color coordination is one of the most approachable parts of styling, but it
is hard to reason about objectively. StyleLens turns it into a small, explainable
pipeline: detection → color extraction → harmony heuristics. It is a compact,
end-to-end demonstration of object detection, classic color analysis, and a
clean Streamlit interface — useful as a learning project and a portfolio piece.

## 3. Features

- Upload an outfit image in the browser (Streamlit).
- YOLO-based clothing detection with bounding boxes and labels, plus
  cross-class duplicate suppression (no more "midi-dress" *and*
  "long-dress" boxes on the same garment).
- **Segmentation-aware color extraction**: GrabCut isolates garment pixels
  from skin and background before K-means clustering in CIELAB space.
- **Pattern detection**: striped/patterned garments report a primary and
  secondary color instead of a single misleading average.
- Adaptive shadow/glare filtering that preserves genuinely black or white
  garments.
- 26 fashion color names (navy, burgundy, camel, olive, …) and hex codes.
- Outfit-wide color palette display with split swatches for patterns.
- Transparent, rule-based harmony score (0–100) with feedback; secondary
  colors of patterned items count toward the palette.
- Optional Claude-powered style analysis (color theory, designer context,
  occasion fit).
- Central configuration in `config.py`, overridable via `STYLELENS_*`
  environment variables.

## 4. Tech stack

- Python
- [Ultralytics YOLO](https://docs.ultralytics.com/) for object detection
- OpenCV (drawing) and NumPy (array work)
- scikit-learn (K-means clustering)
- Streamlit (UI)
- Pandas (results table)
- Pillow (image I/O)

## 5. Project pipeline

```
Upload image
    │
    ▼
YOLO detection  ──►  bounding boxes + class labels
    │
    ▼
Crop each item  ──►  K-means dominant color  ──►  hex + color name
    │
    ▼
Aggregate colors  ──►  rule-based harmony score  ──►  feedback
    │
    ▼
Streamlit display (images, palette, score, feedback)
```

## 6. Installation

```bash
# 1. Clone or download this repo, then enter it
cd stylelens

# 2. (Recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 7. How to train YOLO

You need a clothing-detection dataset in YOLO format and a `data.yaml` file.

1. Copy the example config and edit it for your dataset:

   ```bash
   cp data/data.yaml.example data/data.yaml
   ```

   Update the paths and class names so they match your data.

2. Run training:

   ```bash
   python train.py                          # defaults: 60 epochs, cosine LR, early stopping
   python train.py --model yolo11s.pt --device 0 --batch 32   # GPU, more accurate model
   ```

   Defaults include fashion-appropriate augmentation (no vertical flips,
   mild rotation, lighting variation) and early stopping (`--patience`).
   On CPU a full run takes many hours — Google Colab's free GPU is the
   practical route; see the notes at the top of `train.py`.

3. Copy the trained weights into `models/` so the app can find them:

   ```bash
   cp runs/detect/train/weights/best.pt models/best.pt
   ```

## 8. How to run the Streamlit app

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501),
upload an outfit image, and review the results. If `models/best.pt` is
missing, the app will show a clear message telling you to add a model first.

You can also run a single prediction from the command line:

```bash
python predict.py --image path/to/outfit.jpg
```

The annotated image is saved to `examples/output/`.

## 9. Example output description

For a typical full-body outfit photo you will see:

- The original image next to an annotated image with labeled boxes.
- A table of detected items, each with a confidence score, color name, and hex.
- A row of color swatches forming the outfit palette.
- A harmony score (e.g. `78/100`) with a progress bar.
- A few feedback lines, such as "The colors are visually coherent." or
  "Adding a neutral item could make it more balanced."

## 10. Limitations

- Detection quality depends entirely on the dataset and model used.
  StyleLens ships with a baseline `models/best.pt` (12 clothing classes,
  lightly trained); retrain on your own data for better accuracy.
- Color naming is approximate (nearest reference color in RGB space), not
  perceptually exact.
- The harmony score is a set of simple heuristics, **not** an objective or
  expert fashion judgment.
- Lighting, shadows, and busy backgrounds can affect color extraction.
- It analyzes color combination only; fit, texture, and occasion are out of scope.

## 11. Future improvements

- Move to an instance-segmentation model (YOLO11-seg) for exact garment masks.
- Support multiple outfits / batch analysis and exportable reports.
- Season-aware (color season) palette suggestions.
- Provide a small pre-trained demo model for quick testing.
- Dockerfile + CI pipeline for deployment.

---

### Ethical note

StyleLens is designed to comment only on **clothing and color harmony**. It must
not be used to evaluate or rank people. The scoring is intentionally transparent
and limited so the tool stays a styling aid, not a judgment of any individual.
