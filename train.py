"""
train.py
─────────
Full three-phase training pipeline for the Deepfake Detector.

Phase 1 (epochs  1–5):   Freeze DenseNet backbone → train head only (LR=1e-3)
Phase 2 (epochs  6–20):  Unfreeze last 2 dense blocks (LR=1e-4)
Phase 3 (epochs 21–30):  Full fine-tune with cosine annealing (LR=1e-5)

Usage
─────
    python train.py                     # full training (GPU recommended)
    python train.py --subset 10000      # fast smoke-test on 10k images
    python train.py --resume            # resume from last checkpoint
    python train.py --epochs1 3 --epochs2 10 --epochs3 7   # custom schedule
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm

import config
from dataset import get_dataloaders
from model import build_model, load_model, DeepfakeDetector
from utils import (
    AverageMeter,
    EarlyStopping,
    compute_metrics,
    overfitting_report,
    plot_learning_curves,
    save_history,
    print_metrics_table,
)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train Deepfake Detector")
    p.add_argument("--subset",  type=int,   default=None,  help="Use N images per run (debug mode)")
    p.add_argument("--resume",  action="store_true",       help="Resume from last checkpoint")
    p.add_argument("--epochs1", type=int, default=config.PHASE1_EPOCHS)
    p.add_argument("--epochs2", type=int, default=config.PHASE2_EPOCHS)
    p.add_argument("--epochs3", type=int, default=config.PHASE3_EPOCHS)
    p.add_argument("--batch",   type=int, default=config.BATCH_SIZE)
    p.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    p.add_argument("--no-amp",  action="store_true",       help="Disable mixed precision")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# One epoch training
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: DeepfakeDetector,
    loader,
    optimizer,
    criterion,
    device: torch.device,
    scaler,
    epoch: int,
    use_amp: bool,
) -> Tuple[float, float]:
    """
    Run one full training epoch.
    Returns (avg_loss, accuracy).
    """
    model.train()
    loss_meter = AverageMeter("loss")
    correct = 0
    total   = 0

    pbar = tqdm(loader, desc=f"  Train Epoch {epoch}", leave=False, unit="batch")

    for imgs, labels in pbar:
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.float().to(device, non_blocking=True).unsqueeze(1)  # (N,1)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.autocast(device_type=device.type):
                logits = model(imgs)
                loss   = criterion(logits, labels)
            scaler.scale(loss).backward()
            # Gradient clipping (avoids exploding grads during partial unfreeze)
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Track metrics
        probs   = torch.sigmoid(logits).detach()
        preds   = (probs >= 0.5).long()
        correct += (preds == labels.long()).sum().item()
        total   += labels.size(0)
        loss_meter.update(loss.item(), labels.size(0))

        pbar.set_postfix(loss=f"{loss_meter.avg:.4f}", acc=f"{correct/total:.3f}")

    acc = correct / total
    return loss_meter.avg, acc


# ─────────────────────────────────────────────────────────────────────────────
# Validation pass
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(
    model: DeepfakeDetector,
    loader,
    criterion,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float]:
    """Run validation. Returns (avg_loss, accuracy)."""
    model.eval()
    loss_meter = AverageMeter("val_loss")
    correct = 0
    total   = 0

    for imgs, labels in tqdm(loader, desc="  Val  ", leave=False, unit="batch"):
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.float().to(device, non_blocking=True).unsqueeze(1)

        if use_amp:
            with torch.autocast(device_type=device.type):
                logits = model(imgs)
                loss   = criterion(logits, labels)
        else:
            logits = model(imgs)
            loss   = criterion(logits, labels)

        probs   = torch.sigmoid(logits)
        preds   = (probs >= 0.5).long()
        correct += (preds == labels.long()).sum().item()
        total   += labels.size(0)
        loss_meter.update(loss.item(), labels.size(0))

    acc = correct / total
    return loss_meter.avg, acc


# ─────────────────────────────────────────────────────────────────────────────
# Phase runner
# ─────────────────────────────────────────────────────────────────────────────

def run_phase(
    phase: int,
    model: DeepfakeDetector,
    train_loader,
    val_loader,
    n_epochs: int,
    lr: float,
    history: Dict[str, List],
    device: torch.device,
    use_amp: bool,
    early_stopper: EarlyStopping,
) -> bool:
    """
    Train one phase. Mutates `history` in place.
    Returns True if early stopping fired, False otherwise.
    """
    print(f"\n{'═'*60}")
    print(f"  PHASE {phase}  |  {n_epochs} epochs  |  LR={lr}")
    print(f"{'═'*60}")

    # ── Criterion (label smoothing reduces overconfidence) ────────────────────
    criterion = nn.BCEWithLogitsLoss(
        reduction="mean",
        pos_weight=None,      # dataset is balanced; skip class weighting here
    )
    # Manual label smoothing (PyTorch BCEWithLogitsLoss doesn't have it built-in)
    # Wrap to apply smoothing
    smooth = config.LABEL_SMOOTHING

    class SmoothedBCE(nn.Module):
        def forward(self, logits, targets):
            targets_smooth = targets * (1 - smooth) + 0.5 * smooth
            return nn.functional.binary_cross_entropy_with_logits(logits, targets_smooth)

    criterion = SmoothedBCE()

    # ── Optimizer ─────────────────────────────────────────────────────────────
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=config.WEIGHT_DECAY,
        betas=(0.9, 0.999),
    )

    # ── Scheduler ─────────────────────────────────────────────────────────────
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=config.COSINE_T0,
        T_mult=config.COSINE_T_MULT,
        eta_min=lr * 0.01,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for epoch in range(1, n_epochs + 1):
        global_ep = len(history["train_loss"]) + 1
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler, global_ep, use_amp
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device, use_amp)
        scheduler.step(epoch - 1)

        elapsed = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"  Ep {global_ep:3d} | "
            f"TrainLoss {train_loss:.4f}  TrainAcc {train_acc:.3f} | "
            f"ValLoss {val_loss:.4f}  ValAcc {val_acc:.3f} | "
            f"LR {current_lr:.2e} | {elapsed:.0f}s"
        )

        # ── Save last checkpoint ──────────────────────────────────────────────
        config.LAST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model_state_dict": model.state_dict(), "history": history, "epoch": global_ep},
            config.LAST_MODEL_PATH,
        )

        # ── Early stopping ────────────────────────────────────────────────────
        if early_stopper(val_loss, model):
            return True  # Signal: stop all phases

    return False  # Continue to next phase


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    use_amp = not args.no_amp and torch.cuda.is_available()

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  🖥   Device : {device}")
    if torch.cuda.is_available():
        print(f"  🎮   GPU    : {torch.cuda.get_device_name(0)}")
        print(f"  🔢   VRAM   : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  ⚡   AMP    : {'enabled' if use_amp else 'disabled'}\n")

    # ── Data ─────────────────────────────────────────────────────────────────
    print("  Loading dataset...")
    train_loader, val_loader, _ = get_dataloaders(
        subset_size=args.subset,
        batch_size=args.batch,
        num_workers=args.workers,
    )

    # ── History ───────────────────────────────────────────────────────────────
    history: Dict[str, List] = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":   [],
    }

    # ── Model ─────────────────────────────────────────────────────────────────
    if args.resume and config.LAST_MODEL_PATH.exists():
        print(f"  Resuming from {config.LAST_MODEL_PATH}")
        ckpt = torch.load(config.LAST_MODEL_PATH, map_location=device)
        model = build_model(device, pretrained=False, freeze_backbone=False)
        model.load_state_dict(ckpt["model_state_dict"])
        history = ckpt.get("history", history)
        start_epoch = ckpt.get("epoch", 0)
        print(f"  Resumed at epoch {start_epoch}")
    else:
        model = build_model(device, pretrained=True, freeze_backbone=True)

    # ── Early stopper (shared across all phases) ───────────────────────────────
    early_stopper = EarlyStopping(
        patience=config.PATIENCE,
        checkpoint_path=config.BEST_MODEL_PATH,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 1: Head-only warm-up
    # ─────────────────────────────────────────────────────────────────────────
    stopped = run_phase(
        phase=1, model=model,
        train_loader=train_loader, val_loader=val_loader,
        n_epochs=args.epochs1, lr=config.PHASE1_LR,
        history=history, device=device, use_amp=use_amp,
        early_stopper=early_stopper,
    )

    if not stopped:
        # ── Phase 2: Unfreeze last 2 dense blocks ──────────────────────────
        print("\n  🔓  Unfreezing last 2 DenseNet blocks…")
        model.unfreeze_last_blocks(n_blocks=2)
        stats = model.count_params()
        print(f"      Trainable params: {stats['trainable']:,}")

        stopped = run_phase(
            phase=2, model=model,
            train_loader=train_loader, val_loader=val_loader,
            n_epochs=args.epochs2, lr=config.PHASE2_LR,
            history=history, device=device, use_amp=use_amp,
            early_stopper=early_stopper,
        )

    if not stopped:
        # ── Phase 3: Full fine-tune ────────────────────────────────────────
        print("\n  🔓  Full fine-tune — unfreezing entire backbone…")
        model.unfreeze_all()
        stats = model.count_params()
        print(f"      Trainable params: {stats['trainable']:,}")

        run_phase(
            phase=3, model=model,
            train_loader=train_loader, val_loader=val_loader,
            n_epochs=args.epochs3, lr=config.PHASE3_LR,
            history=history, device=device, use_amp=use_amp,
            early_stopper=early_stopper,
        )

    # ── Save history ──────────────────────────────────────────────────────────
    history_path = config.OUTPUT_DIR / "training_history.json"
    save_history(history, history_path)
    print(f"\n  💾  History saved → {history_path}")

    # ── Learning curves ───────────────────────────────────────────────────────
    plot_learning_curves(history)

    # ── Fit diagnosis ─────────────────────────────────────────────────────────
    report = overfitting_report(history)
    print(report)

    # ── Final val metrics using best checkpoint ───────────────────────────────
    print("\n  Loading best checkpoint for validation metrics…")
    best_model = load_model(str(config.BEST_MODEL_PATH), device)
    best_model.eval()

    all_probs  = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            probs = torch.sigmoid(best_model(imgs)).cpu().squeeze().numpy()
            if probs.ndim == 0:
                probs = np.array([probs])
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())

    metrics = compute_metrics(np.array(all_labels), np.array(all_probs))
    print_metrics_table(metrics, header="Validation Metrics (Best Checkpoint)")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  Training complete!")
    print(f"  Best model → {config.BEST_MODEL_PATH}")
    print(f"  Run `python evaluate.py` to get full test metrics + Grad-CAM")
    print("═"*60 + "\n")


if __name__ == "__main__":
    main()
