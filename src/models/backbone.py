import timm
import torch.nn as nn

class Backbone(nn.Module):
    def __init__(self, model_name="efficientnet_b0", pretrained=True):
        super().__init__()
        # num_classes=0 strips off the original ImageNet classification head,
        # leaving just the feature-extraction layers
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.out_features = self.model.num_features

    def forward(self, x):
        return self.model(x)