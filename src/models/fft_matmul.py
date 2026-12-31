"""
FFT log-magnitude spectrum as matrix multiplications (export- and TensorRT-friendly).

Computes the same thing as src/models/fft_branch.compute_fft_features:
    log(|fftshift(fft2(x))| + 1e-8)   over the last two dims (H, W)
but with fixed DFT matrices instead of torch.fft, which ONNX/TensorRT cannot run.

2-D DFT of a real image X (H x W):  Y = F_H X F_W^T,  F = C + iS
  real(Y) = C_H X C_W^T - S_H X S_W^T
  imag(Y) = C_H X S_W^T + S_H X C_W^T
fftshift is folded into the matrices by reordering their rows.
All maths runs in float32 (the DC term can exceed the FP16 range); the result is cast
back to the input dtype, so the rest of an FP16 model stays FP16.

Self-test:  python3 -m src.models.fft_matmul
"""

import math

import torch
import torch.nn as nn


def shifted_dft_matrices(n):
    """cos and sin parts of the n-point DFT matrix with fftshift applied to the output rows."""
    k = torch.arange(n, dtype=torch.float64)
    freq = (torch.arange(n) - n // 2) % n              # row i holds frequency (i - n//2) mod n
    angle = -2.0 * math.pi * torch.outer(freq.to(torch.float64), k) / n
    return torch.cos(angle), torch.sin(angle)


class DFTLogMagnitude(nn.Module):
    def __init__(self, height=224, width=None, eps=1e-8):
        super().__init__()
        width = width or height
        ch, sh = shifted_dft_matrices(height)
        cw, sw = shifted_dft_matrices(width)
        # persistent=False: not saved in checkpoints, so state_dicts are unchanged
        self.register_buffer("ch", ch.float(), persistent=False)
        self.register_buffer("sh", sh.float(), persistent=False)
        self.register_buffer("cw_t", cw.t().contiguous().float(), persistent=False)
        self.register_buffer("sw_t", sw.t().contiguous().float(), persistent=False)
        self.eps = eps
        self.height, self.width = height, width

    def forward(self, x):
        out_dtype = x.dtype
        xf = x.float()
        ch, sh = self.ch.float(), self.sh.float()
        cw_t, sw_t = self.cw_t.float(), self.sw_t.float()
        a_re = torch.matmul(ch, xf)                    # (H,H) @ (B,C,H,W)
        a_im = torch.matmul(sh, xf)
        y_re = torch.matmul(a_re, cw_t) - torch.matmul(a_im, sw_t)
        y_im = torch.matmul(a_re, sw_t) + torch.matmul(a_im, cw_t)
        magnitude = torch.sqrt(y_re * y_re + y_im * y_im)
        return torch.log(magnitude + self.eps).to(out_dtype)


def _self_test():
    from src.models.fft_branch import compute_fft_features

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(4, 3, 224, 224, device=device)
    ref = compute_fft_features(x)
    out = DFTLogMagnitude(224).to(device)(x)
    diff = (out - ref).abs()
    print(f"device={device}  shape={tuple(out.shape)}")
    print(f"abs diff: median {diff.median().item():.2e}  99.9th pct {diff.flatten().quantile(0.999).item():.2e}"
          f"  max {diff.max().item():.2e}")
    print(f"reference value range: {ref.min().item():.2f} to {ref.max().item():.2f}")
    ok = diff.median().item() < 1e-4
    print("PASS: matches torch.fft" if ok else "CHECK: larger difference than expected")


if __name__ == "__main__":
    _self_test()