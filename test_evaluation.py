import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dataset import FaceDataset
from evaluate import save_evaluation
from gradcam import GradCAM
from model import build_model
from utils import compute_metrics


class DetectorTests(unittest.TestCase):
    def test_metrics_report(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.2, 0.6, 0.7, 0.8])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "out" / "report.json"
            save_evaluation(path, "private/weights.pt", 0.5, labels, compute_metrics(labels, scores))
            result = json.loads(path.read_text())
            self.assertEqual(result["metrics"]["accuracy"], 0.75)
            self.assertEqual(result["generated_images"], 2)
            self.assertEqual(result["checkpoint"], "weights.pt")

    def test_bad_input_does_not_become_a_black_training_sample(self):
        with self.assertRaisesRegex(ValueError, "Unreadable face image"):
            FaceDataset([Path("does-not-exist.jpg")], [1])[0]

    def test_gradcam_on_cpu_without_pretrained_weights(self):
        model = build_model(torch.device("cpu"), pretrained=False)
        cam = GradCAM(model)
        try:
            result = cam(torch.randn(1, 3, 64, 64))
            self.assertEqual(result.shape, (64, 64))
            self.assertTrue(np.isfinite(result).all())
            self.assertGreaterEqual(result.min(), 0)
            self.assertLessEqual(result.max(), 1)
        finally:
            cam.remove_hooks()
