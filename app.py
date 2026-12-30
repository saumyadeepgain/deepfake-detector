"""
app.py
───────
Streamlit web demo for the Deepfake / AI-Generated Face Detector.

Features
--------
  • Drag-and-drop image upload
  • Real-time inference with confidence meter
  • Interactive Grad-CAM heatmap overlay
  • Gallery of Grad-CAM results from evaluate.py
  • Model performance dashboard (metrics + plots)

Run with:
    streamlit run app.py --server.address 127.0.0.1
"""

import sys
from pathlib import Path
from io import BytesIO

import numpy as np
import torch
from PIL import Image
import streamlit as st

# ── Ensure project root is on path ───────────────────────────────────────────
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from dataset import get_gradcam_transform, get_val_transform
from gradcam import GradCAM, overlay_heatmap, denormalise, apply_colormap
from model import load_model, DeepfakeDetector
from review_ui import INFERENCE_LOCK, gallery_bounds


# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Generated-face score | Research demo",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Dark background */
  .stApp { background-color: #0d1117; color: #e6edf3; }
  [data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }

  /* Header gradient */
  .hero-title {
    font-family: system-ui, sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #58a6ff 0%, #bc8cff 50%, #ff7b72 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0;
  }
  .hero-subtitle {
    color: #8b949e;
    font-size: 1.1rem;
    margin-top: 4px;
    margin-bottom: 24px;
  }

  /* Cards */
  .metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    transition: border-color 0.2s;
  }
  .metric-card:hover { border-color: #58a6ff; }
  .metric-value {
    font-size: 2.2rem;
    font-weight: 700;
    color: #58a6ff;
  }
  .metric-label {
    font-size: 0.85rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }

  /* Verdict badges */
  .badge-fake {
    background: linear-gradient(135deg, #da3633, #ff6b6b);
    color: white;
    padding: 8px 24px;
    border-radius: 50px;
    font-size: 1.3rem;
    font-weight: 700;
    display: inline-block;
  }
  .badge-real {
    background: linear-gradient(135deg, #1a7f37, #3fb950);
    color: white;
    padding: 8px 24px;
    border-radius: 50px;
    font-size: 1.3rem;
    font-weight: 700;
    display: inline-block;
  }

  /* Progress bar colours */
  div[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #58a6ff, #bc8cff) !important;
  }

  /* Divider */
  hr { border-color: #30363d; }

  /* Uploader */
  [data-testid="stFileUploader"] {
    background: #161b22;
    border: 2px dashed #30363d;
    border-radius: 12px;
    padding: 16px;
    transition: border-color 0.2s;
  }
  [data-testid="stFileUploader"]:hover { border-color: #58a6ff; }

  /* Section headers */
  .section-header {
    font-size: 1.25rem;
    font-weight: 700;
    color: #e6edf3;
    border-left: 4px solid #58a6ff;
    padding-left: 12px;
    margin: 20px 0 12px 0;
  }

  /* Footer */
  .footer {
    color: #8b949e;
    font-size: 0.82rem;
    text-align: center;
    padding-top: 30px;
    border-top: 1px solid #30363d;
    margin-top: 40px;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Model loading (cached)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model…")
def load_detector():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = config.BEST_MODEL_PATH
    if not ckpt.exists():
        return None, device, "Model not found. Train first with `python train.py`."
    try:
        model = load_model(str(ckpt), device)
        model.eval()
        return model, device, None
    except Exception as e:
        return None, device, str(e)


# ─────────────────────────────────────────────────────────────────────────────
# Inference helper
# ─────────────────────────────────────────────────────────────────────────────

def predict(model, pil_img: Image.Image, device, alpha=0.45):
    """Run inference and Grad-CAM on a PIL image."""
    transform = get_gradcam_transform()
    img_tensor = transform(pil_img.resize((config.IMG_SIZE, config.IMG_SIZE))).unsqueeze(0).to(device)

    # Shared cached model: keep hook registration, forward/backward, removal
    # and the ordinary prediction in the same process-wide critical section.
    with INFERENCE_LOCK:
        gcam = GradCAM(model, layer_name=config.GRADCAM_LAYER)
        try:
            heatmap = gcam(img_tensor)
        finally:
            gcam.remove_hooks()
        with torch.no_grad():
            prob_fake = torch.sigmoid(model(img_tensor)).item()

    # Overlay
    img_np  = np.array(pil_img.resize((config.IMG_SIZE, config.IMG_SIZE)).convert("RGB"), dtype=np.uint8)
    overlay = overlay_heatmap(img_np, heatmap, alpha=alpha)
    heatmap_rgb = apply_colormap(heatmap)

    return prob_fake, img_np, heatmap_rgb, overlay


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🔍 Deepfake Detector")
    st.caption("Local research only: trusted checkpoint, permitted image, no shared or public service.")
    st.markdown("---")

    model, device, model_error = load_detector()

    if model_error:
        st.error(model_error)
    else:
        st.success("✅ Model loaded")
        st.markdown(f"**Device:** `{device}`")
        if torch.cuda.is_available():
            st.markdown(f"**GPU:** `{torch.cuda.get_device_name(0)}`")

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    threshold = st.slider(
        "Decision Threshold",
        min_value=0.1, max_value=0.9, value=0.5, step=0.05,
        help="Generated-class score at or above this threshold selects the generated label; not an authenticity decision."
    )
    show_heatmap = st.checkbox("Show raw heatmap", value=False)
    alpha = st.slider("Overlay blend strength", 0.1, 0.8, 0.45, 0.05)

    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown("""
    Binary classifier distinguishing **real human faces**
    from **StyleGAN-generated fakes**.

    **Architecture**: DenseNet121 (ImageNet pretrained)  
    **Explainability**: Grad-CAM heatmaps  
    **Dataset**: 140k Real and Fake Faces (Kaggle)
    """)


# ─────────────────────────────────────────────────────────────────────────────
# Main layout
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<p class="hero-title">🔍 Generated-face research demo</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-subtitle">Inspect a generated-class score on a permitted image — '
    'DenseNet121 and generated-class Grad-CAM.</p>',
    unsafe_allow_html=True
)

st.caption("Research demo for a specific face dataset. Use only images you have permission to analyze. A score cannot verify authenticity, "
           "and highlighted regions do not prove manipulation.")
tab1, tab2, tab3 = st.tabs(["🖼️ Analyze Image", "📊 Model Performance", "🎨 Grad-CAM Gallery"])


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1: Analyze
# ─────────────────────────────────────────────────────────────────────────────

with tab1:
    uploaded = st.file_uploader(
        "Drop a face image here (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    if uploaded is not None:
        if model is None:
            st.error("⚠️ Model not loaded. Run `python train.py` first.")
        else:
            try:
                with Image.open(BytesIO(uploaded.read())) as source:
                    pil_img = source.convert("RGB")
            except (OSError, ValueError):
                st.error("Unable to read this image. Choose a valid JPEG, PNG or WebP file.")
                st.stop()

            with st.spinner("Analyzing with Grad-CAM…"):
                prob_fake, img_np, heatmap_rgb, overlay = predict(model, pil_img, device, alpha=alpha)
                is_fake = prob_fake >= threshold

            # ── Verdict ──────────────────────────────────────────────────────
            verdict_html = (
                '<span class="badge-fake">Model prediction · Generated</span>' if is_fake
                else '<span class="badge-real">Model prediction · Photograph</span>'
            )
            conf = prob_fake if is_fake else 1 - prob_fake

            col_verdict, col_conf = st.columns([1, 2])
            with col_verdict:
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown(verdict_html, unsafe_allow_html=True)
                st.markdown(f"**Selected-class score · {conf:.1%}**")
            with col_conf:
                st.markdown("##### Generated-class score")
                st.progress(float(prob_fake))
                st.caption(f"Raw score: {prob_fake:.4f}  |  Threshold: {threshold}")

            st.markdown("---")

            # ── Image panels ─────────────────────────────────────────────────
            cols = st.columns(3 if show_heatmap else 2)
            with cols[0]:
                st.markdown('<p class="section-header">Original</p>', unsafe_allow_html=True)
                st.image(img_np, use_container_width=True)
            if show_heatmap:
                with cols[1]:
                    st.markdown('<p class="section-header">Grad-CAM Heatmap</p>', unsafe_allow_html=True)
                    st.image(heatmap_rgb, use_container_width=True)
                    st.caption("Bright areas support the generated class, even when the predicted class is photograph.")
            with cols[-1]:
                st.markdown('<p class="section-header">Grad-CAM Overlay</p>', unsafe_allow_html=True)
                st.image(overlay, use_container_width=True)

            # ── Explanation ───────────────────────────────────────────────────
            with st.expander("📖 How to read the Grad-CAM"):
                st.markdown("""
                **Grad-CAM (Gradient-weighted Class Activation Mapping)** highlights the
                image regions that most influenced the model's decision.

                - 🔴 **Red/hot areas** = stronger local contribution to the generated-class score
                - 🔵 **Blue/cool areas** = weaker positive contribution to that score

                Highlighted areas may reflect irrelevant cues (compression, cropping or background). They are not proven manipulation features or an authenticity finding.
                """)

    else:
        # Placeholder
        st.markdown("""
        <div style="
            border: 2px dashed #30363d;
            border-radius: 16px;
            padding: 60px;
            text-align: center;
            color: #8b949e;
            background: #161b22;
            margin-top: 20px;
        ">
            <div style="font-size: 3rem;">🖼️</div>
            <div style="font-size: 1.2rem; margin-top: 12px; font-weight: 600; color: #e6edf3;">
                Upload an image you have permission to analyze
            </div>
            <div style="font-size: 0.9rem; margin-top: 8px;">
                Supports JPG, PNG, WEBP — any portrait or face image
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2: Model Performance Dashboard
# ─────────────────────────────────────────────────────────────────────────────

with tab2:
    st.markdown("### 📈 Model Performance")

    plot_dir = config.PLOT_DIR

    # ── Metric cards from training history ────────────────────────────────────
    history_path = config.OUTPUT_DIR / "training_history.json"

    if history_path.exists():
        import json
        with open(history_path) as f:
            hist = json.load(f)

        best_val_acc  = max(hist["val_acc"])
        best_val_loss = min(hist["val_loss"])
        total_epochs  = len(hist["train_loss"])
        final_gap     = hist["train_acc"][-1] - hist["val_acc"][-1]

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{best_val_acc:.2%}</div>
                <div class="metric-label">Best Val Accuracy</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{best_val_loss:.4f}</div>
                <div class="metric-label">Best Val Loss</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{total_epochs}</div>
                <div class="metric-label">Total Epochs</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            fit_status = "Overfit" if final_gap > 0.05 else "Good Fit"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="font-size:1.5rem">{fit_status}</div>
                <div class="metric-label">Fit Diagnosis (gap={final_gap:.1%})</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
    else:
        st.info("ℹ️ No training history found. Train the model first with `python train.py`.")

    # ── Plot images ───────────────────────────────────────────────────────────
    plot_files = {
        "Learning Curves":             plot_dir / "learning_curves.png",
        "ROC Curve":                   plot_dir / "roc_curve.png",
        "Confusion Matrix":            plot_dir / "confusion_matrix.png",
        "Prediction Distribution":     plot_dir / "prediction_distribution.png",
    }

    available = {k: v for k, v in plot_files.items() if v.exists()}

    if not available:
        st.warning("No plots found. Run `python evaluate.py` to generate them.")
    else:
        for title, path in available.items():
            st.markdown(f"#### {title}")
            st.image(str(path), use_container_width=True)
            st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3: Grad-CAM Gallery
# ─────────────────────────────────────────────────────────────────────────────

with tab3:
    st.markdown("### 🎨 Grad-CAM Visualisation Gallery")
    st.markdown(
        "Each panel shows: **Original** | **Grad-CAM Heatmap** | **Overlay** "
        "— generated on held-out test images."
    )

    gradcam_dir = config.GRADCAM_DIR
    gcam_files  = sorted(gradcam_dir.glob("gradcam_*.png"))

    if not gcam_files:
        st.info(
            "No Grad-CAM images found yet.\n\n"
            "Run `python evaluate.py` to generate them."
        )
    else:
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            show_type = st.radio(
                "Filter by class",
                ["All", "Real only", "Fake only"],
                horizontal=True,
            )

        if show_type == "Real only":
            gcam_files = [f for f in gcam_files if "real" in f.name]
        elif show_type == "Fake only":
            gcam_files = [f for f in gcam_files if "fake" in f.name]

        bounds = gallery_bounds(len(gcam_files))
        if bounds is None:
            st.info("No gallery images match this filter.")
            gcam_files = []
        elif bounds[1] == 1:
            gcam_files = gcam_files[:1]
        else:
            low, high, default = bounds
            n_display = st.slider("Max images to show", low, high, default, 1)
            gcam_files = gcam_files[:n_display]

        for i, img_path in enumerate(gcam_files):
            label = "🤖 AI-GENERATED" if "fake" in img_path.name else "👤 REAL"
            color = "#ff7b72" if "fake" in img_path.name else "#3fb950"
            st.markdown(
                f'<p style="color:{color}; font-weight:600; margin-bottom:4px;">'
                f'Sample {i+1} — {label}</p>',
                unsafe_allow_html=True
            )
            st.image(str(img_path), use_container_width=True)
            st.markdown("<br>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="footer">
    Deepfake Detector · DenseNet121 + Grad-CAM ·
    Dataset: <a href="https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces" style="color:#58a6ff;">
    140k Real and Fake Faces</a> ·
    Reference: Selvaraju et al. (2017) Grad-CAM
</div>
""", unsafe_allow_html=True)
