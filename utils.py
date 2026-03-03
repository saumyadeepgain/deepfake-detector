"""
utils.py
─────────
Shared utilities for training and evaluation:
  • EarlyStopping
  • AverageMeter
  • compute_metrics()  — accuracy, precision, recall, F1, ROC-AUC, R²
  • plot_learning_curves()
  • plot_confusion_matrix()
  • plot_roc_curve()
  • print_metrics_table()
  • overfitting_report()
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
    r2_score,
)

import config


# ─────────────────────────────────────────────────────────────────────────────
# Training utilities
# ─────────────────────────────────────────────────────────────────────────────

class AverageMeter:
    """Tracks a running mean of a scalar (e.g. loss, accuracy)."""

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val   = 0.0
        self.sum   = 0.0
        self.count = 0
        self.avg   = 0.0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count

    def __repr__(self):
        return f"{self.name}: {self.avg:.4f}"


class EarlyStopping:
    """
    Stop training when val loss has not improved for `patience` epochs.
    Saves the best model checkpoint automatically.
    """

    def __init__(
        self,
        patience: int = config.PATIENCE,
        min_delta: float = 1e-4,
        checkpoint_path: Path = config.BEST_MODEL_PATH,
        verbose: bool = True,
    ):
        self.patience         = patience
        self.min_delta        = min_delta
        self.checkpoint_path  = Path(checkpoint_path)
        self.verbose          = verbose

        self.best_loss   = float("inf")
        self.counter     = 0
        self.should_stop = False

    def __call__(self, val_loss: float, model) -> bool:
        """
        Call after each epoch.
        Returns True if training should stop.
        """
        import torch
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
            # Save best checkpoint
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model_state_dict": model.state_dict(), "val_loss": val_loss},
                self.checkpoint_path,
            )
            if self.verbose:
                print(f"    ✅  Val loss improved → {val_loss:.4f}. Checkpoint saved.")
        else:
            self.counter += 1
            if self.verbose:
                print(
                    f"    ⏳  No improvement ({self.counter}/{self.patience}). "
                    f"Best: {self.best_loss:.4f}"
                )
            if self.counter >= self.patience:
                self.should_stop = True
                if self.verbose:
                    print(f"\n  ⛔  Early stopping triggered after {self.patience} epochs without improvement.")

        return self.should_stop


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute a comprehensive set of classification metrics.

    Parameters
    ----------
    y_true  : int array (0=real, 1=fake)
    y_probs : float array P(fake)
    threshold : decision boundary

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1, roc_auc, r2
    """
    y_pred = (y_probs >= threshold).astype(int)

    metrics = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_true, y_probs),
        "r2":        r2_score(y_true, y_probs),   # regression R² on probabilities
    }
    return metrics


def print_metrics_table(metrics: Dict[str, float], header: str = "Test Metrics"):
    """Pretty-print metrics."""
    width = 40
    print("\n" + "═" * width)
    print(f"  {header}")
    print("═" * width)
    for k, v in metrics.items():
        print(f"  {k:<12} :  {v:.4f}")
    print("═" * width)


# ─────────────────────────────────────────────────────────────────────────────
# Overfitting / underfitting diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def overfitting_report(
    history: Dict[str, List[float]],
    threshold_gap: float = 0.05,
) -> str:
    """
    Analyse the training history and classify the model's fit status.

    Criteria
    --------
    Overfitting  : final train_acc >> val_acc (gap > threshold_gap)
    Underfitting : both train_acc and val_acc are low (< 0.75)
    Good fit     : otherwise

    Returns
    -------
    Fit status string for reporting.
    """
    tr_accs = history.get("train_acc", [])
    vl_accs = history.get("val_acc",   [])

    if not tr_accs or not vl_accs:
        return "insufficient history"

    final_tr = tr_accs[-1]
    final_vl = vl_accs[-1]
    gap      = final_tr - final_vl

    if final_tr < 0.75 and final_vl < 0.75:
        status = "UNDERFITTING"
        detail = (
            f"Both train_acc ({final_tr:.2%}) and val_acc ({final_vl:.2%}) "
            "are low. Consider more capacity or fewer regularisation constraints."
        )
    elif gap > threshold_gap:
        status = "OVERFITTING"
        detail = (
            f"Train_acc ({final_tr:.2%}) >> Val_acc ({final_vl:.2%}), "
            f"gap = {gap:.2%}. Consider stronger augmentation or weight decay."
        )
    else:
        status = "GOOD FIT"
        detail = (
            f"Train_acc ({final_tr:.2%}) ≈ Val_acc ({final_vl:.2%}), "
            f"gap = {gap:.2%}. Model generalises well."
        )

    report = f"\n{'═'*50}\n  Fit Diagnosis: {status}\n  {detail}\n{'═'*50}"
    return report


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

DARK_BG   = "#0d1117"
PANEL_BG  = "#161b22"
ACCENT1   = "#58a6ff"   # blue
ACCENT2   = "#f78166"   # coral
ACCENT3   = "#3fb950"   # green
ACCENT4   = "#d2a8ff"   # purple
TEXT_CLR  = "#e6edf3"
GRID_CLR  = "#30363d"


def _apply_dark_style(ax, title: str = ""):
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=TEXT_CLR)
    ax.xaxis.label.set_color(TEXT_CLR)
    ax.yaxis.label.set_color(TEXT_CLR)
    if title:
        ax.set_title(title, color=TEXT_CLR, fontsize=12, fontweight="bold", pad=10)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)
    ax.grid(True, color=GRID_CLR, linewidth=0.5, alpha=0.7)


def plot_learning_curves(
    history: Dict[str, List[float]],
    save_dir: Path = config.PLOT_DIR,
):
    """
    Two-panel figure: Loss (left) and Accuracy (right) over epochs.
    Annotates the epoch where best val metric was achieved.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(DARK_BG)

    # ── Loss ──────────────────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], color=ACCENT1, linewidth=2, label="Train Loss", marker="o", markersize=3)
    ax.plot(epochs, history["val_loss"],   color=ACCENT2, linewidth=2, label="Val Loss",   marker="s", markersize=3)
    best_ep = int(np.argmin(history["val_loss"])) + 1
    ax.axvline(best_ep, color=ACCENT3, linestyle="--", linewidth=1.2, alpha=0.8, label=f"Best epoch ({best_ep})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(facecolor=PANEL_BG, labelcolor=TEXT_CLR, framealpha=0.9)
    _apply_dark_style(ax, "Training & Validation Loss")

    # ── Accuracy ──────────────────────────────────────────────────────────────
    ax = axes[1]
    ax.plot(epochs, [a * 100 for a in history["train_acc"]], color=ACCENT1, linewidth=2, label="Train Acc", marker="o", markersize=3)
    ax.plot(epochs, [a * 100 for a in history["val_acc"]],   color=ACCENT2, linewidth=2, label="Val Acc",   marker="s", markersize=3)
    best_ep_acc = int(np.argmax(history["val_acc"])) + 1
    ax.axvline(best_ep_acc, color=ACCENT3, linestyle="--", linewidth=1.2, alpha=0.8, label=f"Best epoch ({best_ep_acc})")
    ax.axhline(92, color=ACCENT4, linestyle=":", linewidth=1, alpha=0.7, label="92% target")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(50, 101)
    ax.legend(facecolor=PANEL_BG, labelcolor=TEXT_CLR, framealpha=0.9)
    _apply_dark_style(ax, "Training & Validation Accuracy")

    plt.tight_layout()
    out = save_dir / "learning_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  📊  Learning curves → {out}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_dir: Path = config.PLOT_DIR,
):
    """Plot normalised confusion matrix with annotation."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(DARK_BG)

    labels = ["REAL", "FAKE"]

    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ["Confusion Matrix (counts)", "Confusion Matrix (normalised)"],
        ["d", ".2%"],
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=labels, yticklabels=labels,
            ax=ax, linewidths=0.5, linecolor=GRID_CLR,
            cbar_kws={"shrink": 0.8},
        )
        ax.set_facecolor(PANEL_BG)
        ax.set_xlabel("Predicted", color=TEXT_CLR, fontsize=11)
        ax.set_ylabel("Actual",    color=TEXT_CLR, fontsize=11)
        ax.set_title(title,        color=TEXT_CLR, fontsize=12, fontweight="bold")
        ax.tick_params(colors=TEXT_CLR)

    plt.tight_layout()
    out = save_dir / "confusion_matrix.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  📊  Confusion matrix → {out}")


def plot_roc_curve(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    auc: float,
    save_dir: Path = config.PLOT_DIR,
):
    """Plot ROC curve with AUC shaded area."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, y_probs)

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(DARK_BG)

    ax.fill_between(fpr, tpr, alpha=0.15, color=ACCENT1)
    ax.plot(fpr, tpr, color=ACCENT1, linewidth=2.5, label=f"DenseNet121 (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color=GRID_CLR, linestyle="--", linewidth=1.2, label="Random classifier")
    ax.scatter([0], [1], s=80, color=ACCENT3, zorder=5, label="Perfect classifier")

    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.legend(facecolor=PANEL_BG, labelcolor=TEXT_CLR, framealpha=0.9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    _apply_dark_style(ax, "ROC Curve — Deepfake Detector")

    plt.tight_layout()
    out = save_dir / "roc_curve.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  📊  ROC curve → {out}")


def plot_prediction_distribution(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    save_dir: Path = config.PLOT_DIR,
):
    """
    KDE distribution of predicted probabilities for REAL and FAKE classes.
    Ideal model: two well-separated peaks at 0 and 1.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(DARK_BG)

    real_probs = y_probs[y_true == 0]
    fake_probs = y_probs[y_true == 1]

    ax.hist(real_probs, bins=50, density=True, alpha=0.6, color=ACCENT3, label="REAL")
    ax.hist(fake_probs, bins=50, density=True, alpha=0.6, color=ACCENT2, label="FAKE")
    ax.axvline(0.5, color="white", linestyle="--", linewidth=1.5, label="Decision boundary (0.5)")

    ax.set_xlabel("P(FAKE)")
    ax.set_ylabel("Density")
    ax.legend(facecolor=PANEL_BG, labelcolor=TEXT_CLR, framealpha=0.9)
    _apply_dark_style(ax, "Prediction Score Distribution")

    plt.tight_layout()
    out = save_dir / "prediction_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  📊  Prediction distribution → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# History persistence
# ─────────────────────────────────────────────────────────────────────────────

def save_history(history: Dict, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(history, f, indent=2)


def load_history(path: Path) -> Dict:
    with open(path) as f:
        return json.load(f)
