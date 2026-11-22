import torch
import torch.nn as nn

from src.models.backbone import Backbone
from src.models.fft_branch import FFTBranch

class DeepfakeDetector(nn.Module):
    def __init__(self, backbone_name="efficientnet_b0", pretrained=True,
                 fft_features=256, num_classes=2):
        super().__init__()
        self.backbone = Backbone(model_name=backbone_name, pretrained=pretrained)
        self.fft_branch = FFTBranch(out_features=fft_features)

        fused_dim = self.backbone.out_features + fft_features

        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0,3),
            nn.Linear(256, num_classes),
        )
    def forward(self, x):
        spatial_features = self.backbone(x)
        freq_features = self.fft_branch(x)
        fused = torch.cat([spatial_features, freq_features], dim=1)
        return self.classifier(fused)
