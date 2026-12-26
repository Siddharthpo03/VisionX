import torch
import torch.nn as nn

from src.models.backbone import Backbone
from src.models.fft_branch import FFTBranch

VARIANTS = ("fused", "spatial", "fft")


class DeepfakeDetector(nn.Module):
    """Dual-stream deepfake detector.

    variant:
      "fused"   - EfficientNet spatial stream + FFT frequency stream (main model)
      "spatial" - EfficientNet stream only (ablation)
      "fft"     - FFT stream only (ablation)
    """

    def __init__(self, backbone_name="efficientnet_b0", pretrained=True,
                 fft_features=256, num_classes=2, variant="fused"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant

        # Build modules in the same order as the original model, so the
        # "fused" variant is identical to earlier runs (weights + RNG use).
        fused_dim = 0
        if variant in ("fused", "spatial"):
            self.backbone = Backbone(model_name=backbone_name, pretrained=pretrained)
            fused_dim += self.backbone.out_features
        if variant in ("fused", "fft"):
            self.fft_branch = FFTBranch(out_features=fft_features)
            fused_dim += fft_features

        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(inplace=True),
            # All reported runs used dropout 0 (the original line was
            # nn.Dropout(0,3), which Python reads as p=0). Kept at 0.0 so
            # every experiment uses the same model.
            nn.Dropout(0.0),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        feats = []
        if self.variant in ("fused", "spatial"):
            feats.append(self.backbone(x))
        if self.variant in ("fused", "fft"):
            feats.append(self.fft_branch(x))
        fused = feats[0] if len(feats) == 1 else torch.cat(feats, dim=1)
        return self.classifier(fused)