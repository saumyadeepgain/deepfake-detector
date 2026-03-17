"""
evaluate.py
────────────
Full evaluation suite for the trained Deepfake Detector.

Outputs
───────
  outputs/plots/
    ├── learning_curves.png        (if history file present)
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── prediction_distribution.png

  outputs/gradcam/
    └── gradcam_NNNN_{real|fake}.png  (20 samples)

  Console
    └── Full classification report + all scalar metrics
        + overfitting/underfitting diagnosis
        + R² score

Usage
─────
    python evaluate.py
    python evaluate.py --subset 5000   # quick eval on a subset
    python evaluate.py --no-gradcam    # skip Grad-CAM (saves time)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report
from tqdm import tqdm

import config
from dataset import get_dataloaders, get_test_dataset
from model import load_model
from gradcam import run_gradcam_batch
from utils import (
    compute_metrics,
    overfitting_report,
    plot_confusion_matrix,
    plot_learning_curves,
    plot_prediction_distribution,
    plot_roc_curve,
    print_metrics_table,
    load_history,
)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Deepfake Detector")
    p.add_argument("--subset",     type=int, default=None, help="Evaluate on N images")
    p.add_argument("--no-gradcam", action="store_true",   help="Skip Grad-CAM generation")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (default: best)")
    p.add_argument("--threshold",  type=float, default=0.5, help="Decision threshold")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Inference on test set
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, loader, device) -> tuple:
    """
    Run model on all batches in `loader`.

    Returns
    -------
    (y_true, y_probs) as numpy arrays
    """
    model.eval()
    all_probs  = []
    all_labels = []

    for imgs, labels in tqdm(loader, desc="  Inference", unit="batch"):
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        probs  = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.numpy().tolist())

    return np.array(all_labels), np.array(all_probs)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  🖥   Device : {device}")

    # ── Checkpoint ────────────────────────────────────────────────────────────
    ckpt_path = args.checkpoint or str(config.BEST_MODEL_PATH)
    if not Path(ckpt_path).exists():
        print(f"\n  ❌  Checkpoint not found: {ckpt_path}")
        print("  Run  `python train.py`  first to train the model.")
        sys.exit(1)

    print(f"  Loading checkpoint: {ckpt_path}")
    model = load_model(ckpt_path, device)
    print("  ✅  Model loaded.")

    # ── Data ─────────────────────────────────────────────────────────────────
    print("\n  Loading test data…")
    _, _, test_loader = get_dataloaders(subset_size=args.subset)

    # ── Inference ─────────────────────────────────────────────────────────────
    print("\n  Running inference on test set…")
    y_true, y_probs = run_inference(model, test_loader, device)
    y_pred = (y_probs >= args.threshold).astype(int)

    # ── Scalar metrics ────────────────────────────────────────────────────────
    metrics = compute_metrics(y_true, y_probs, threshold=args.threshold)
    print_metrics_table(metrics, header="Test Set Metrics")

    # ── Goal check ────────────────────────────────────────────────────────────
    print("\n  ── Performance Targets ─────────────────────────────────────")
    acc_target  = metrics["accuracy"] >= 0.92
    auc_target  = metrics["roc_auc"] >= 0.97
    r2_target   = metrics["r2"] >= 0.70
    print(f"  Accuracy ≥ 92% : {'✅' if acc_target else '❌'}  ({metrics['accuracy']:.2%})")
    print(f"  ROC-AUC  ≥ 97% : {'✅' if auc_target else '❌'}  ({metrics['roc_auc']:.4f})")
    print(f"  R² score ≥ 0.70: {'✅' if r2_target  else '❌'}  ({metrics['r2']:.4f})")

    # ── Detailed classification report ────────────────────────────────────────
    print("\n  ── Classification Report ──────────────────────────────────")
    print(classification_report(y_true, y_pred, target_names=["REAL", "FAKE"], digits=4))

    # ── Overfitting diagnosis ─────────────────────────────────────────────────
    history_path = config.OUTPUT_DIR / "training_history.json"
    if history_path.exists():
        history = load_history(history_path)
        # Re-plot curves in case they weren't saved
        plot_learning_curves(history)
        # Diagnosis
        report = overfitting_report(history)
        print(report)
    else:
        print("\n  ℹ️  No training history found — skipping overfitting diagnosis.")
        print("  (Run evaluate.py after train.py to get the full report.)")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\n  Generating plots…")
    plot_confusion_matrix(y_true, y_pred)
    plot_roc_curve(y_true, y_probs, auc=metrics["roc_auc"])
    plot_prediction_distribution(y_true, y_probs)

    # ── Grad-CAM ──────────────────────────────────────────────────────────────
    if not args.no_gradcam:
        print("\n  Generating Grad-CAM visualisations…")
        test_ds = get_test_dataset(subset_size=args.subset)
        run_gradcam_batch(
            model=model,
            dataset=test_ds,
            device=device,
            n_samples=config.GRADCAM_SAMPLES,
            save_dir=config.GRADCAM_DIR,
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  Evaluation complete!")
    print(f"  Plots    → {config.PLOT_DIR}")
    print(f"  Grad-CAM → {config.GRADCAM_DIR}")
    print(f"\n  Launch the demo UI with:")
    print("      streamlit run app.py")
    print("═"*60 + "\n")


if __name__ == "__main__":
    main()
