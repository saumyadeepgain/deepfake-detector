# Face image classification with DenseNet121 and Grad-CAM

[**Inspect held-out errors and thresholds**](https://saumyadeep-gain.onrender.com/models/vision.html) · [Training and evaluation notes](https://github.com/saumyadeepgain/feature-prioritization-engine/blob/main/studies/validation.md)

The [cross-generator experiment](https://github.com/saumyadeepgain/feature-prioritization-engine/tree/main/studies/round2) trains on 6,144 real and generated images plus 1,536 transformed copies. With the same 0.50 cutoff on each 1,024-image comparison, the residual ensemble reached **75.88%** on StyleGAN, **91.89%** on DeepFakeFace text-to-image and **75.49%** on held-out inpainting. The previous mixed model scored 61.91% on that last set. Resizing and JPEG compression reduced the new inpainting result to **59.77%**. On an additional 256 matched source IDs, inpainting accuracy reached 75.78% before compression. These controlled image experiments cannot authenticate arbitrary photographs.

A frozen DenseNet-121 with a trained classifier head scored 88/128 correct at threshold 0.50 and ROC AUC 0.778 on one real-versus-synthetic face dataset. These results do not establish manipulation detection across cameras, video or new generators. The site uses saved predictions and contains no faces.

Train a binary classifier to distinguish photographs from StyleGAN-generated faces, then inspect which regions increase the model’s generated-face score. The local Streamlit app lets you change the decision threshold and compare the original image with a heatmap.

[Model](model.py) · [Training](train.py) · [Evaluation](evaluate.py) · [Grad-CAM](gradcam.py) · [App](app.py)

**Project status.** Training and evaluation code are available. The trained head is kept separately. The public study above provides held-out results. The earlier 92% accuracy figure is a target. The included CPU tests verify the code path with random weights and synthetic inputs.

## Run a local check

With Python 3.11 in a fresh virtual environment, run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_evaluation
```

These checks exercise Grad-CAM on CPU, synthetic image augmentation, invalid image handling and the evaluation report. The review UI gallery bounds have separate standard-library tests: `python -m unittest -v test_review_ui`. No Kaggle credentials or pretrained weights are needed for the tests.

## Train and inspect a model

1. Obtain [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) under the dataset’s terms. Use `python setup_dataset.py` or extract the files into `data/real_vs_fake/real-vs-fake/`. Both `train/` and `test/` should contain `real/` and `fake/` directories.
2. Run `python train.py`. The training script fits the classification head first, then unfreezes the last two dense blocks and finally the full backbone. The default checkpoint is `outputs/models/densenet121_best.pth`.
3. Run `python evaluate.py --threshold 0.5` to score the test set and export the plots. Choose any alternative threshold on validation data before evaluating.
4. Launch `python -m streamlit run app.py --server.address 127.0.0.1` and use an image you have permission to analyze.

| Output | What to inspect |
| --- | --- |
| `outputs/evaluation.json` | Checkpoint filename, class counts, decision threshold, precision, recall, F1 and ROC-AUC |
| `outputs/plots/` | Confusion matrix, score distributions, ROC curve and learning curves when training history exists |
| `outputs/gradcam/` | Examples from the same test dataset using the evaluation threshold |

## How to interpret a prediction

The DenseNet backbone extracts visual features. A classification head produces one logit. A sigmoid maps it to a score, and a threshold assigns the class. [Grad-CAM](https://arxiv.org/abs/1610.02391) weights the final dense block’s feature maps by gradients for the generated class.

A bright region can reflect compression, cropping or background cues. The score cannot authenticate an image or identify a specific manipulation. Testing other generators, cameras and compression levels is necessary before drawing conclusions beyond this dataset.

[Model architecture reference](https://arxiv.org/abs/1608.06993) · [Exploratory notebook](notebooks/analysis.ipynb) · [MIT license](LICENSE)

## Portfolio review and limitations

[Open the offline evidence brief](docs/review.html). It summarizes the code paths and the original validation gaps without showing faces or simulated model metrics. Live Streamlit inference remains conditional on a trusted, locally trained checkpoint and a permitted input. The application does not authenticate an image or identify a specific manipulation. Keep evaluations and galleries local unless you have rights to publish every image.

**Local single-user boundary.** Do not publish the image upload interface or create a tunnel. Use only a provenance-verified checkpoint and an image you have permission to process; do not upload sensitive portraits. The process-wide inference lock serializes mutable Grad-CAM hooks and model calls; the pure synthetic concurrency check is not a multi-user privacy or load test. No public inference release is approved.
