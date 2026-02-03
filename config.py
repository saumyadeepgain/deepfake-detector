"""
config.py — Central hyperparameter and path configuration.
All training settings live here so train.py / evaluate.py stay clean.
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
DATA_DIR    = BASE_DIR / "data"
OUTPUT_DIR  = BASE_DIR / "outputs"
MODEL_DIR   = OUTPUT_DIR / "models"
PLOT_DIR    = OUTPUT_DIR / "plots"
GRADCAM_DIR = OUTPUT_DIR / "gradcam"

# After running setup_dataset.py the raw zip is extracted here:
REAL_DIR  = DATA_DIR / "real_vs_fake" / "real-vs-fake" / "train" / "real"
FAKE_DIR  = DATA_DIR / "real_vs_fake" / "real-vs-fake" / "train" / "fake"
# Test split lives here after setup:
TEST_REAL = DATA_DIR / "real_vs_fake" / "real-vs-fake" / "test" / "real"
TEST_FAKE = DATA_DIR / "real_vs_fake" / "real-vs-fake" / "test" / "fake"

# ──────────────────────────────────────────────
# Image settings
# ──────────────────────────────────────────────
IMG_SIZE   = 224          # DenseNet121 canonical input
CHANNELS   = 3
MEAN       = [0.485, 0.456, 0.406]   # ImageNet stats
STD        = [0.229, 0.224, 0.225]

# ──────────────────────────────────────────────
# Dataset splits
# ──────────────────────────────────────────────
VAL_FRAC   = 0.10    # fraction of full dataset → validation
TEST_FRAC  = 0.10    # fraction of full dataset → test
RANDOM_SEED = 42

# ──────────────────────────────────────────────
# Training hyperparameters
# ──────────────────────────────────────────────
BATCH_SIZE    = 64
NUM_WORKERS   = 4
PIN_MEMORY    = True

# Three-phase schedule
PHASE1_EPOCHS = 5    # head-only warm-up
PHASE2_EPOCHS = 15   # partial unfreeze
PHASE3_EPOCHS = 10   # full fine-tune

PHASE1_LR = 1e-3
PHASE2_LR = 1e-4
PHASE3_LR = 1e-5

WEIGHT_DECAY      = 1e-4
LABEL_SMOOTHING   = 0.1    # prevents overconfidence
DROPOUT1          = 0.5
DROPOUT2          = 0.3

# CosineAnnealingWarmRestarts
COSINE_T0         = 5      # first restart cycle length (epochs)
COSINE_T_MULT     = 2

# Early stopping
PATIENCE          = 7      # epochs with no val-loss improvement

# ──────────────────────────────────────────────
# Grad-CAM
# ──────────────────────────────────────────────
GRADCAM_LAYER     = "features.denseblock4"
GRADCAM_SAMPLES   = 20   # number of test images to visualise

# ──────────────────────────────────────────────
# Subset mode (for fast smoke-testing on CPU)
# ──────────────────────────────────────────────
SUBSET_SIZE       = None   # set to e.g. 5000 via CLI --subset flag

# ──────────────────────────────────────────────
# Model checkpoint
# ──────────────────────────────────────────────
BEST_MODEL_PATH   = MODEL_DIR / "densenet121_best.pth"
LAST_MODEL_PATH   = MODEL_DIR / "densenet121_last.pth"
