"""
TensorRT smoke test: can this machine build and run a TensorRT engine?

Steps (on a tiny CNN, not the real detector):
  1. Export a small PyTorch model to ONNX.
  2. Build TensorRT engines in FP32 and FP16.
  3. Run them on the GPU and compare outputs with PyTorch.
  4. Try ONNX Runtime with the TensorRT and CUDA execution providers.

Works with both older (FP16 builder flag) and newer (strongly typed) TensorRT APIs.

Usage:
    python3 scripts/trt_smoke_test.py
"""

import os
import tempfile

import numpy as np
import torch
import torch.nn as nn
import tensorrt as trt

LOGGER = trt.Logger(trt.Logger.WARNING)


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.net(x)


def export_onnx(model, dummy, path):
    torch.onnx.export(model, dummy, path, input_names=["input"], output_names=["logits"],
                      opset_version=17, do_constant_folding=True)


def build_engine(onnx_path, fp16, strongly_typed):
    builder = trt.Builder(LOGGER)
    flags = 0
    if strongly_typed:
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, LOGGER)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print("  ONNX parser error:", parser.get_error(i))
            raise RuntimeError("ONNX parsing failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)  # 512 MB
    if fp16 and not strongly_typed:
        config.set_flag(trt.BuilderFlag.FP16)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Engine build failed")
    return trt.Runtime(LOGGER).deserialize_cuda_engine(serialized)


def run_engine(engine, x):
    """Run a single-input, single-output engine using torch CUDA tensors as buffers."""
    context = engine.create_execution_context()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    in_name = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
    out_name = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)

    in_dtype = torch.float16 if engine.get_tensor_dtype(in_name) == trt.DataType.HALF else torch.float32
    out_dtype = torch.float16 if engine.get_tensor_dtype(out_name) == trt.DataType.HALF else torch.float32
    x = x.to(dtype=in_dtype).contiguous()
    out = torch.empty(tuple(engine.get_tensor_shape(out_name)), dtype=out_dtype, device="cuda")

    context.set_tensor_address(in_name, x.data_ptr())
    context.set_tensor_address(out_name, out.data_ptr())
    stream = torch.cuda.current_stream()
    ok = context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    if not ok:
        raise RuntimeError("Engine execution failed")
    return out.float()


def main():
    assert torch.cuda.is_available(), "CUDA not available"
    print(f"TensorRT {trt.__version__} | torch {torch.__version__} | GPU {torch.cuda.get_device_name(0)}")
    torch.manual_seed(0)
    model = TinyNet().cuda().eval()
    x = torch.randn(1, 3, 224, 224, device="cuda")
    with torch.no_grad():
        ref = model(x).float()

    has_fp16_flag = hasattr(trt.BuilderFlag, "FP16")
    print(f"FP16 builder flag available: {has_fp16_flag}")

    with tempfile.TemporaryDirectory() as tmp:
        fp32_onnx = os.path.join(tmp, "tiny_fp32.onnx")
        export_onnx(model, x, fp32_onnx)

        # FP32 engine
        engine = build_engine(fp32_onnx, fp16=False, strongly_typed=False)
        diff = (run_engine(engine, x) - ref).abs().max().item()
        print(f"[FP32 engine]  built and ran OK, max |TRT - torch| = {diff:.2e}")

        # FP16 engine: builder flag if available, else a half-precision ONNX + strongly typed network
        if has_fp16_flag:
            engine16 = build_engine(fp32_onnx, fp16=True, strongly_typed=False)
            mode = "FP16 builder flag"
        else:
            fp16_onnx = os.path.join(tmp, "tiny_fp16.onnx")
            export_onnx(model.half(), x.half(), fp16_onnx)
            model.float()
            engine16 = build_engine(fp16_onnx, fp16=True, strongly_typed=True)
            mode = "strongly typed FP16 network"
        diff16 = (run_engine(engine16, x) - ref).abs().max().item()
        print(f"[FP16 engine]  built and ran OK via {mode}, max |TRT - torch| = {diff16:.2e}")

        # ONNX Runtime execution providers
        try:
            import onnxruntime as ort
            for providers in (["TensorrtExecutionProvider", "CUDAExecutionProvider"], ["CUDAExecutionProvider"]):
                try:
                    sess = ort.InferenceSession(fp32_onnx, providers=providers)
                    out = sess.run(None, {"input": x.cpu().numpy()})[0]
                    d = np.abs(out - ref.cpu().numpy()).max()
                    print(f"[ONNX Runtime] {providers[0]} -> active {sess.get_providers()[0]}, max diff {d:.2e}")
                except Exception as e:
                    print(f"[ONNX Runtime] {providers[0]} failed: {str(e).splitlines()[0][:150]}")
        except ImportError:
            print("[ONNX Runtime] not installed")

    print("\nSmoke test finished. If both engines ran OK, TensorRT works on this machine.")


if __name__ == "__main__":
    main()