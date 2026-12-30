"""
model.py
─────────
DenseNet121 binary classifier for deepfake detection.

Architecture
────────────
  DenseNet121 backbone (ImageNet pretrained)
    └─ features.denseblock4  ← Grad-CAM hook point
  GlobalAveragePooling
  Dense(1024 → 512) + BN + ReLU + Dropout(0.5)
  Dense(512  → 256) + BN + ReLU + Dropout(0.3)
  Dense(256  →   1)          ← sigmoid → P(fake)
"""

import torch
import torch.nn as nn
import torchvision.models as models

import config


class DeepfakeDetector(nn.Module):
    """
    DenseNet121-based binary classifier.

    Parameters
    ----------
    pretrained : bool
        Load ImageNet weights for the backbone (strongly recommended).
    dropout1 : float
        Dropout rate after first FC layer.
    dropout2 : float
        Dropout rate after second FC layer.
    freeze_backbone : bool
        If True, freeze all DenseNet parameters (used in Phase 1 warm-up).
    """

    def __init__(
        self,
        pretrained: bool = True,
        dropout1: float = config.DROPOUT1,
        dropout2: float = config.DROPOUT2,
        freeze_backbone: bool = True,
    ):
        super().__init__()

        # ── Backbone ──────────────────────────────────────────────────────────
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.densenet121(weights=weights)

        # Remove the original classifier — we only keep the feature extractor
        self.features = backbone.features      # outputs (N, 1024, 7, 7)
        self.relu     = nn.ReLU(inplace=True)
        self.gap      = nn.AdaptiveAvgPool2d((1, 1))  # → (N, 1024, 1, 1)

        # ── Custom head ───────────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            # Block 1
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout1),
            # Block 2
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout2),
            # Output
            nn.Linear(256, 1),
        )

        # Weight initialisation for the new head
        self._init_head()

        # Phase 1: freeze everything except the head
        if freeze_backbone:
            self.freeze_backbone()

    # ─────────────────────────────────────────────────────────────────────────

    def _init_head(self):
        """Kaiming He init for linear layers in the custom head."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # ─────────────────────────────────────────────────────────────────────────

    def freeze_backbone(self):
        """Freeze DenseNet features — used in Phase 1 warm-up."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_last_blocks(self, n_blocks: int = 2):
        """
        Unfreeze the last n dense blocks + norm5 for Phase 2 fine-tuning.

        DenseNet121 blocks: denseblock1, denseblock2, denseblock3, denseblock4
        """
        # Always unfreeze norm5 (final BN before GAP)
        for param in self.features.norm5.parameters():
            param.requires_grad = True

        block_names = [f"denseblock{i}" for i in range(4, 4 - n_blocks, -1)]
        for name in block_names:
            block = getattr(self.features, name, None)
            if block is not None:
                for param in block.parameters():
                    param.requires_grad = True

    def unfreeze_all(self):
        """Full fine-tune — Phase 3."""
        for param in self.parameters():
            param.requires_grad = True

    # ─────────────────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns raw logits (shape: [N, 1]).
        Apply sigmoid externally (BCEWithLogitsLoss expects logits).
        """
        feat = self.features(x)        # (N, 1024, H, W)
        feat = self.relu(feat)
        feat = self.gap(feat)          # (N, 1024, 1, 1)
        feat = torch.flatten(feat, 1)  # (N, 1024)
        logits = self.classifier(feat) # (N, 1)
        return logits

    # ─────────────────────────────────────────────────────────────────────────

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return a sigmoid score in [0, 1]; calibration is not established."""
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))

    # ─────────────────────────────────────────────────────────────────────────

    def count_params(self) -> dict:
        """Return trainable vs total parameter counts."""
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_model(
    device: torch.device,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> DeepfakeDetector:
    """
    Instantiate and move model to `device`.
    Prints parameter summary.
    """
    model = DeepfakeDetector(
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    )
    model = model.to(device)

    stats = model.count_params()
    print(
        f"  Model  : DenseNet121 + Custom Head\n"
        f"  Params : {stats['total']:,} total  |  "
        f"{stats['trainable']:,} trainable"
    )
    return model


def load_model(checkpoint_path: str, device: torch.device) -> DeepfakeDetector:
    """Load a saved checkpoint and return the model in eval mode."""
    model = DeepfakeDetector(pretrained=False, freeze_backbone=False)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    # Handle both raw state_dict and wrapped checkpoint formats
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model
