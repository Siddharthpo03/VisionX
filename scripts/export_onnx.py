"""
Export a trained VisionX checkpoint to ONNX (FP32 and FP16), with the FFT computed by
matrix multiplication (src/models/fft_matmul.py) so TensorRT can run it.

Before exporting, it checks that the patched model gives the same outputs as the
original torch.fft model.

Usage:
    python3 scripts/export_onnx.py --checkpoint checkpoints/efficientnet_b0_all_s42.pt
Outputs (default): checkpoints/onnx/<run>_fp32.onnx and <run>_fp16.onnx
"""

import argparse
import sys
import types
from pathlib import Path

import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.detector import DeepfakeDetector          # noqa: E402
from src.models.fft_matmul import DFTLogMagnitude          # noqa: E402


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = DeepfakeDetector(backbone_name=ckpt["backbone"], pretrained=False,
                             variant=ckpt.get("variant", "fused"))
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), ckpt


def patch_fft(model, image_size):
    """Replace torch.fft in the FFT branch with DFTLogMagnitude (same maths, exportable)."""
    if not hasattr(model, "fft_branch"):
        return model
    branch = model.fft_branch
    branch.dft = DFTLogMagnitude(image_size).to(next(model.parameters()).device)

    def forward(self, x):
        features = self.conv_layers(self.dft(x))
        return self.fc(features.flatten(1))

    branch.forward = types.MethodType(forward, branch)
    return model


def export(model, dummy, path):
    torch.onnx.export(model, dummy, str(path), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, do_constant_folding=True)
    onnx.checker.check_model(onnx.load(str(path)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dir", default="checkpoints/onnx")
    args = parser.parse_args()

    device = "cuda"
    ref_model, ckpt = load_model(args.checkpoint, device)
    image_size = ckpt.get("image_size", 224)
    run_name = ckpt.get("run_name", Path(args.checkpoint).stem)
    print(f"Checkpoint: {run_name} | variant={ckpt.get('variant', 'fused')} | image_size={image_size}")

    # 1) Equivalence check: original (torch.fft) vs patched (matmul FFT)
    exp_model = patch_fft(load_model(args.checkpoint, device)[0], image_size)
    torch.manual_seed(0)
    x = torch.randn(8, 3, image_size, image_size, device=device)
    with torch.no_grad():
        ref = ref_model(x)
        out = exp_model(x)
    p_ref, p_out = ref.softmax(1)[:, 1], out.softmax(1)[:, 1]
    print(f"Equivalence: max |logit diff| = {(ref - out).abs().max().item():.2e}, "
          f"max |prob diff| = {(p_ref - p_out).abs().max().item():.2e}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2) FP32 ONNX
    fp32_path = out_dir / f"{run_name}_fp32.onnx"
    export(exp_model, x[:1], fp32_path)
    print(f"Saved {fp32_path} ({fp32_path.stat().st_size / 1e6:.1f} MB)")

    # 3) FP16 ONNX: whole model in half, but the DFT buffers stay FP32 (FFT runs in FP32)
    model16 = patch_fft(load_model(args.checkpoint, device)[0], image_size).half()
    if hasattr(model16, "fft_branch"):
        model16.fft_branch.dft.float()
    with torch.no_grad():
        out16 = model16(x.half()).float()
    print(f"FP16 PyTorch check: max |prob diff vs FP32| = "
          f"{(out16.softmax(1)[:, 1] - p_ref).abs().max().item():.2e}")
    fp16_path = out_dir / f"{run_name}_fp16.onnx"
    export(model16, x[:1].half(), fp16_path)
    print(f"Saved {fp16_path} ({fp16_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()