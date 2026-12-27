"""
gradcam.py
───────────
Gradient-weighted Class Activation Mapping (Grad-CAM) for DenseNet121.

Given an input image and a trained DeepfakeDetector, this module:
  1. Registers a forward hook on the target conv layer to capture feature maps.
  2. Registers a backward hook to capture gradients w.r.t. the target layer.
  3. Computes the Grad-CAM heatmap: weighted sum of feature maps.
  4. Upsamples the heatmap to the input image size.
  5. Overlays the heatmap on the original image and saves as PNG.

Reference: Selvaraju et al. (2017) — "Grad-CAM: Visual Explanations from
           Deep Networks via Gradient-based Localization"
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image

import config
from dataset import get_gradcam_transform


# ─────────────────────────────────────────────────────────────────────────────
# Core Grad-CAM class
# ─────────────────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Grad-CAM implementation compatible with DenseNet feature extractor.

    Usage
    -----
    >>> gcam = GradCAM(model, layer_name="features.denseblock4")
    >>> heatmap = gcam(img_tensor)   # shape (224, 224) values in [0, 1]
    >>> gcam.remove_hooks()
    """

    def __init__(self, model: torch.nn.Module, layer_name: str = config.GRADCAM_LAYER):
        self.model = model
        self.layer_name = layer_name

        self._feature_maps: Optional[torch.Tensor] = None
        self._gradients:    Optional[torch.Tensor] = None
        self._hooks = []

        self._register_hooks()

    # ── Hook registration ─────────────────────────────────────────────────────

    def _register_hooks(self):
        """Find the target layer and register forward + backward hooks."""
        target_layer = self._get_layer(self.layer_name)

        # Forward hook: capture the feature-map output
        def forward_hook(module, input, output):
            self._feature_maps = output.detach()

        # Backward hook: capture gradients flowing into this layer
        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._hooks.append(target_layer.register_forward_hook(forward_hook))
        self._hooks.append(target_layer.register_full_backward_hook(backward_hook))

    def _get_layer(self, layer_name: str) -> torch.nn.Module:
        """Navigate model attribute chain, e.g. 'features.denseblock4'."""
        parts = layer_name.split(".")
        module = self.model
        for part in parts:
            module = getattr(module, part)
        return module

    def remove_hooks(self):
        """Clean up hooks after use."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ── Main computation ──────────────────────────────────────────────────────

    def __call__(self, img_tensor: torch.Tensor) -> np.ndarray:
        """
        Compute Grad-CAM heatmap for a single image.

        Parameters
        ----------
        img_tensor : Tensor of shape (1, C, H, W), already on model device.

        Returns
        -------
        heatmap : np.ndarray of shape (H, W), values in [0, 1].
        """
        self.model.eval()

        # Forward pass
        img_tensor = img_tensor.requires_grad_(True)
        logits = self.model(img_tensor)          # (1, 1)
        score  = logits[:, 0]                    # scalar for FAKE class

        # Backward pass
        self.model.zero_grad()
        score.backward()

        # ── Compute weights α_k (global average of gradients over spatial dims)
        grads   = self._gradients                # (1, C, H', W')
        fmaps   = self._feature_maps             # (1, C, H', W')
        weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # ── Weighted sum of feature maps
        cam = (weights * fmaps).sum(dim=1, keepdim=True)   # (1, 1, H', W')
        cam = F.relu(cam)                                    # discard negatives

        # ── Upsample to input image size
        target_size = (img_tensor.shape[2], img_tensor.shape[3])
        cam = F.interpolate(cam, size=target_size, mode="bilinear", align_corners=False)

        # ── Normalise to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam


# ─────────────────────────────────────────────────────────────────────────────
# Overlay helpers
# ─────────────────────────────────────────────────────────────────────────────

def apply_colormap(heatmap: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """Convert a [0,1] heatmap to a coloured uint8 RGB image."""
    heatmap_uint8 = np.uint8(255 * heatmap)
    coloured = cv2.applyColorMap(heatmap_uint8, colormap)
    coloured = cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB)
    return coloured


def overlay_heatmap(
    original_img: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Blend the Grad-CAM heatmap with the original image.

    Parameters
    ----------
    original_img : np.ndarray (H, W, 3), uint8, RGB
    heatmap      : np.ndarray (H, W), float in [0, 1]
    alpha        : blending weight for the heatmap

    Returns
    -------
    blended : np.ndarray (H, W, 3), uint8
    """
    coloured = apply_colormap(heatmap)
    blended  = cv2.addWeighted(original_img, 1 - alpha, coloured, alpha, 0)
    return blended


def denormalise(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverse ImageNet normalisation and return a uint8 numpy RGB image.
    tensor : (1, C, H, W) or (C, H, W)
    """
    mean = np.array(config.MEAN)
    std  = np.array(config.STD)
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    img = tensor.cpu().permute(1, 2, 0).numpy()  # (H, W, C)
    img = img * std + mean
    img = np.clip(img, 0, 1)
    img = (img * 255).astype(np.uint8)
    return img


# ─────────────────────────────────────────────────────────────────────────────
# High-level visualisation function
# ─────────────────────────────────────────────────────────────────────────────

def visualise_gradcam(
    model: torch.nn.Module,
    img_path: Path,
    device: torch.device,
    label: int,
    save_path: Optional[Path] = None,
    alpha: float = 0.4,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Run Grad-CAM on a single image and produce a 3-panel figure:
      [Original]  [Grad-CAM Heatmap]  [Overlay]

    Parameters
    ----------
    model     : trained DeepfakeDetector in eval mode
    img_path  : path to the raw image file
    device    : torch device
    label     : ground truth (0=REAL, 1=FAKE)
    save_path : if provided, save figure as PNG here
    alpha     : heatmap blend strength

    Returns
    -------
    overlay : np.ndarray (H, W, 3) uint8
    """
    transform = get_gradcam_transform()

    # ── Load + preprocess ────────────────────────────────────────────────────
    pil_img     = Image.open(img_path).convert("RGB").resize((config.IMG_SIZE, config.IMG_SIZE))
    original_np = np.array(pil_img, dtype=np.uint8)

    img_tensor = transform(pil_img).unsqueeze(0).to(device)

    # ── Grad-CAM ─────────────────────────────────────────────────────────────
    gcam    = GradCAM(model, layer_name=config.GRADCAM_LAYER)
    try:
        heatmap = gcam(img_tensor)
    finally:
        gcam.remove_hooks()

    # ── Prediction ───────────────────────────────────────────────────────────
    with torch.no_grad():
        prob_fake = torch.sigmoid(model(img_tensor)).item()
    pred_label = "FAKE" if prob_fake >= threshold else "REAL"
    gt_label   = "FAKE" if label == 1 else "REAL"
    correct    = "✓" if pred_label == gt_label else "✗"

    # ── Build overlay ─────────────────────────────────────────────────────────
    overlay = overlay_heatmap(original_np, heatmap, alpha=alpha)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.patch.set_facecolor("#1a1a2e")

    titles     = ["Original", "Grad-CAM Heatmap", "Overlay"]
    images_show = [original_np, apply_colormap(heatmap), overlay]

    for ax, img_show, title in zip(axes, images_show, titles):
        ax.imshow(img_show)
        ax.set_title(title, color="white", fontsize=11, pad=6)
        ax.axis("off")

    suptitle = (
        f"GT: {gt_label}   |   Pred: {pred_label} ({prob_fake:.2%})   {correct}"
    )
    fig.suptitle(suptitle, color="white", fontsize=13, fontweight="bold", y=1.02)

    # Colorbar for heatmap panel
    sm  = cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    return overlay


# ─────────────────────────────────────────────────────────────────────────────
# Batch Grad-CAM runner
# ─────────────────────────────────────────────────────────────────────────────

def run_gradcam_batch(
    model: torch.nn.Module,
    dataset,       # FaceDataset
    device: torch.device,
    n_samples: int = config.GRADCAM_SAMPLES,
    save_dir: Path = config.GRADCAM_DIR,
    threshold: float = 0.5,
):
    """
    Generate Grad-CAM visualisations for n_samples images from `dataset`.
    Balances real and fake samples automatically.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Pick n_samples/2 real and n_samples/2 fake indices
    real_idxs = [i for i, l in enumerate(dataset.labels) if l == 0]
    fake_idxs = [i for i, l in enumerate(dataset.labels) if l == 1]

    import random
    n_each = n_samples // 2
    selected = (
        random.sample(real_idxs, min(n_each, len(real_idxs))) +
        random.sample(fake_idxs, min(n_each, len(fake_idxs)))
    )

    print(f"\n  Generating {len(selected)} Grad-CAM visualisations → {save_dir}")
    model.eval()

    for i, idx in enumerate(selected):
        img_path = dataset.paths[idx]
        label    = dataset.labels[idx]
        save_path = save_dir / f"gradcam_{i:04d}_{'fake' if label else 'real'}.png"

        try:
            visualise_gradcam(model, img_path, device, label, save_path=save_path, threshold=threshold)
            print(f"    [{i+1}/{len(selected)}] Saved → {save_path.name}")
        except Exception as e:
            print(f"    [{i+1}/{len(selected)}] SKIPPED {img_path.name}: {e}")

    print(f"  ✅  Grad-CAM complete. Saved to {save_dir}\n")
