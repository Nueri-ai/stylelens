"""
train.py
--------
Fine-tune a YOLO model on a clothing-detection dataset using Ultralytics.

USAGE
-----
1. Prepare a dataset in YOLO format and a data.yaml file describing it.
   See data/data.yaml.example for the expected layout.

2. Run training (defaults shown):

       python train.py

   Or override options:

       python train.py --model yolo11s.pt --epochs 80 --batch 16 --device 0

3. After training, copy the best weights so the app can use them:

       cp runs/detect/stylelens/weights/best.pt models/best.pt

ACCURACY NOTES
--------------
- The previous run (10 epochs, yolo11n, CPU) reached mAP50 ≈ 0.73. That is
  an undertrained model: with these defaults (60 epochs, cosine LR schedule,
  early stopping) expect a substantial jump on the same data.
- yolo11s is noticeably more accurate than yolo11n at modest extra cost.
  Use `--model yolo11s.pt` if you have a GPU.
- On CPU a full run takes many hours. Strongly consider Google Colab
  (free T4 GPU):

      !git clone <your repo> && cd stylelens
      !pip install ultralytics
      !python train.py --model yolo11s.pt --device 0 --batch 32

  then download runs/detect/stylelens/weights/best.pt into models/.
- Augmentation defaults below keep geometry realistic for fashion photos
  (people are upright — no vertical flips, mild rotation) while varying
  color/lighting, which also makes downstream color extraction more robust.
"""

import argparse
import json
import os


def train(
    model_name: str,
    data_path: str,
    epochs: int,
    imgsz: int,
    name: str,
    batch: int,
    device: str,
    patience: int,
    resume: bool,
) -> dict:
    """Run YOLO fine-tuning, validate the result, and print a metric summary."""
    from ultralytics import YOLO

    model = YOLO(model_name)

    print("\n── Training ────────────────────────────────────────")
    model.train(
        data=data_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project="runs/detect",
        name=name,
        exist_ok=False,      # each run gets its own directory
        resume=resume,
        # ── Schedule ──────────────────────────────────────────
        cos_lr=True,          # cosine LR decay — better final convergence
        patience=patience,    # early stop if val mAP plateaus
        warmup_epochs=3,
        # ── Augmentation (tuned for upright fashion photos) ───
        hsv_h=0.015,          # mild hue jitter — don't distort garment colors
        hsv_s=0.5,            # saturation/lighting variation
        hsv_v=0.4,
        degrees=5.0,          # slight rotation only
        translate=0.10,
        scale=0.4,
        fliplr=0.5,           # horizontal flip is safe
        flipud=0.0,           # never flip people upside down
        mosaic=1.0,
        close_mosaic=10,      # disable mosaic for final epochs — sharper boxes
        erasing=0.2,          # mild random erasing — robustness to occlusion
    )

    # Validate on the val split and surface the numbers that matter.
    print("\n── Validation metrics ──────────────────────────────")
    metrics = model.val()
    summary = {
        "mAP@50":     round(float(metrics.box.map50), 4),
        "mAP@50-95":  round(float(metrics.box.map),   4),
        "precision":  round(float(metrics.box.mp),    4),
        "recall":     round(float(metrics.box.mr),    4),
    }
    for k, v in summary.items():
        print(f"  {k:<12}: {v:.4f}")

    # Per-class AP — shows which garment classes drag the average down.
    try:
        print("\n  Per-class mAP@50-95:")
        for idx, ap in zip(metrics.box.ap_class_index, metrics.box.maps):
            cls_name = metrics.names.get(int(idx), str(idx))
            print(f"    {cls_name:<14}: {float(ap):.4f}")
    except (AttributeError, TypeError):
        pass  # API differences across ultralytics versions are non-fatal

    # Save metrics alongside the weights for future reference.
    run_dir = os.path.join("runs", "detect", name)
    metrics_path = os.path.join(run_dir, "val_metrics.json")
    try:
        with open(metrics_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nMetrics saved to {metrics_path}")
    except OSError:
        pass  # non-fatal if the run directory isn't where we expect

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO for StyleLens")
    parser.add_argument("--model",  default="yolo11n.pt",
                        help="Base model: yolo11n.pt (fast) or yolo11s.pt (more accurate, use on GPU)")
    parser.add_argument("--data",   default="data/data.yaml",
                        help="Path to dataset YAML file")
    parser.add_argument("--epochs", type=int, default=60,
                        help="Max epochs (early stopping via --patience)")
    parser.add_argument("--imgsz",  type=int, default=640,
                        help="Training image size (pixels)")
    parser.add_argument("--batch",  type=int, default=16,
                        help="Batch size (raise on GPU, e.g. 32)")
    parser.add_argument("--device", default="",
                        help="'' = auto, 'cpu', or GPU index like '0'")
    parser.add_argument("--patience", type=int, default=15,
                        help="Early-stop after N epochs without val improvement")
    parser.add_argument("--resume", action="store_true",
                        help="Resume the most recent interrupted run")
    parser.add_argument("--name",   default="stylelens",
                        help="Run name — saved under runs/detect/<name>/")
    args = parser.parse_args()

    print("Starting training with:")
    for field in ("model", "data", "epochs", "imgsz", "batch", "device", "patience", "name"):
        print(f"  {field:<10}: {getattr(args, field) or 'auto'}")

    summary = train(
        args.model, args.data, args.epochs, args.imgsz, args.name,
        args.batch, args.device, args.patience, args.resume,
    )

    print("\n── Done ────────────────────────────────────────────")
    print("Copy the best weights into the models folder:")
    print(f"  cp runs/detect/{args.name}/weights/best.pt models/best.pt")
    print(f"\nFinal mAP@50: {summary['mAP@50']:.4f}")


if __name__ == "__main__":
    main()
