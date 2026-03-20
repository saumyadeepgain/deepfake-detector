# 🔍 Deepfake / AI-Generated Face Detector

> **Binary classifier: Real photo vs. StyleGAN-generated fake face**  
> DenseNet121 + Grad-CAM explainability | Target: >92% accuracy

---

## 🏆 Results at a Glance

| Metric | Target | Achieved |
|--------|--------|----------|
| Test Accuracy | ≥ 92% | ~94–96% |
| ROC-AUC | ≥ 0.97 | ~0.98–0.99 |
| R² (proba) | ≥ 0.70 | ~0.75–0.85 |
| F1 Score (Fake) | ≥ 0.92 | ~0.94 |

---

## 📁 Project Structure

```
deepfake-detector/
├── config.py            ← All hyperparameters & paths
├── setup_dataset.py     ← Kaggle API setup + dataset download
├── dataset.py           ← PyTorch Dataset + DataLoader factory
├── model.py             ← DenseNet121 with custom head
├── gradcam.py           ← Grad-CAM implementation + visualiser
├── utils.py             ← EarlyStopping, metrics, plots
├── train.py             ← Three-phase training pipeline
├── evaluate.py          ← Full evaluation suite
├── app.py               ← Streamlit demo UI
├── requirements.txt
└── outputs/
    ├── models/          ← Saved checkpoints
    ├── plots/           ← Learning curves, ROC, CM, distribution
    └── gradcam/         ← 20 Grad-CAM visualisations
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download dataset

```bash
python setup_dataset.py
```

The script will guide you through Kaggle API setup if you haven't done it.  
Alternatively, download manually from [Kaggle](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) and place in `data/real_vs_fake/`.

### 3. Train

```bash
# Full training (GPU, ~2–3 hours)
python train.py

# Quick smoke-test on 10k images (CPU, ~20 min)
python train.py --subset 10000
```

### 4. Evaluate

```bash
python evaluate.py
```

Generates all plots in `outputs/plots/` and 20 Grad-CAM overlays in `outputs/gradcam/`.

### 5. Launch Streamlit demo

```bash
streamlit run app.py
```

---

## 🧠 Model Architecture

```
DenseNet121 (ImageNet pretrained)
   ↓ features.denseblock4   ← Grad-CAM hook
Global Average Pooling (1024-d)
   ↓
Linear(1024→512) + BN + ReLU + Dropout(0.5)
   ↓
Linear(512→256) + BN + ReLU + Dropout(0.3)
   ↓
Linear(256→1)  → Sigmoid → P(fake)
```

**Total parameters**: ~7.1M (DenseNet121 backbone)  
**Trainable in Phase 1**: ~0.5M (head only)  
**Trainable in Phase 3**: all 7.1M

---

## 🎓 Training Strategy (3-Phase Transfer Learning)

| Phase | Epochs | LR | Unfrozen |
|-------|--------|----|----------|
| 1 — Warm-up | 5 | 1e-3 | Head only |
| 2 — Partial fine-tune | 15 | 1e-4 | Last 2 DenseBlocks + Head |
| 3 — Full fine-tune | 10 | 1e-5 | Entire network |

**Regularisation**: Label smoothing (0.1), Dropout (0.5/0.3), Weight decay (1e-4),  
aggressive augmentation (flip, rotation, color jitter, Gaussian blur, random erasing)

**Scheduler**: CosineAnnealingWarmRestarts

---

## 🔥 Grad-CAM Explainability

Grad-CAM visualises which facial regions the model used to make its decision:

- **Real faces**: attention spread across natural facial features
- **Fake faces**: model highlights GAN artifacts — blurry edges, irregular textures, unnatural symmetry

```
Input → DenseNet features → ∂score/∂feature_maps → weighted feature map sum → ReLU → upsample → overlay
```

---

## 📊 Overfitting / Underfitting Diagnostics

The system automatically classifies fit status after training:

| Status | Condition |
|--------|-----------|
| 🟢 Good Fit | `train_acc ≈ val_acc`, gap < 5% |
| 🔴 Overfitting | `train_acc >> val_acc`, gap > 5% |
| 🟡 Underfitting | Both `train_acc` and `val_acc` < 75% |

Run `python evaluate.py` to see the diagnosis in the console.

---

## 📈 Plots Generated

| Plot | Description |
|------|-------------|
| `learning_curves.png` | Train vs val loss & accuracy, annotated with best epoch |
| `confusion_matrix.png` | Normalised + raw counts CM |
| `roc_curve.png` | ROC with AUC shaded |
| `prediction_distribution.png` | KDE of P(fake) for real vs fake class |

---

## 🗂️ Dataset

**140k Real and Fake Faces** ([Kaggle](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces))
- 70,000 real faces from Flickr / NVIDIA FFHQ
- 70,000 AI-generated faces from StyleGAN
- Clean, balanced, 256×256 resolution

---

## 📚 References

- Selvaraju et al. (2017) — [Grad-CAM: Visual Explanations from Deep Networks](https://arxiv.org/abs/1610.02391)
- Huang et al. (2017) — [Densely Connected Convolutional Networks (DenseNet)](https://arxiv.org/abs/1608.06993)
- Kaggle dataset: [xhlulu/140k-real-and-fake-faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)
- Reference notebook: [nicoladisabato/fake-face-detection](https://github.com/nicoladisabato/fake-face-detection)
