import torch
import torch.nn as nn


def compute_fft_features(x):
    """
    Convert a batch of images into a log-magnitude frequency spectrum.
    x: tensor of shape [batch, channels, H, W]
    returns: tensor of the same shape, low frequencies in the centre.

    The FFT and fftshift act only on the spatial dims (H, W). The earlier
    version called fftshift without `dim`, which also rolled the batch and
    channel dims, so each image received another image's spectrum.
    The FFT runs in float32 even under mixed precision, for numerical safety.
    """
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        fft = torch.fft.fft2(x, dim=(-2, -1))
        fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))
        magnitude = torch.log(torch.abs(fft_shifted) + 1e-8)
    return magnitude


class FFTBranch(nn.Module):
    def __init__(self, in_channels=3, out_features=256):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, out_features)

    def forward(self, x):
        fft_input = compute_fft_features(x)
        features = self.conv_layers(fft_input)
        features = features.flatten(1)
        return self.fc(features)