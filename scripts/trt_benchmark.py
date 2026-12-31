"""
Latency / throughput benchmark: PyTorch vs TensorRT (FP32, FP16), batch 1 and 16.

Builds missing engines from the ONNX files made by scripts/export_onnx.py, then times every
setting with CUDA events (warm-up first). Also reports how closely each engine's
probabilities match PyTorch FP32 on the same random input.

Usage:
    python3 scripts/trt_benchmark.py --checkpoint checkpoints/efficientnet_b0_all_s42.pt
Output: results/latency_trt.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.export_onnx import load_model                 # noqa: E402
from src.deploy.trt_utils import TRTRunner, build_engine   # noqa: E402


def time_fn(fn, warmup, iters, stream=None):
    stream = stream or torch.cuda.current_stream()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        fn()
        end.record(stream)
        end.synchronize()
        times.append(start.elapsed_time(end))
    return np.array(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/efficientnet_b0_all_s42.pt")
    parser.add_argument("--onnx_dir", default="checkpoints/onnx")
    parser.add_argument("--engine_dir", default="checkpoints/trt")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--out", default="results/latency_trt.csv")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    model, ckpt = load_model(args.checkpoint, "cuda")
    run = ckpt.get("run_name", Path(args.checkpoint).stem)
    size = ckpt.get("image_size", 224)
    print(f"GPU: {torch.cuda.get_device_name(0)} | model: {run}")

    rows = []
    for batch in args.batches:
        x = torch.randn(batch, 3, size, size, device="cuda")
        with torch.no_grad():
            p_ref = model(x).softmax(1)[:, 1]

        settings = []
        # PyTorch FP32 and FP16 (autocast) baselines
        def torch_fp32():
            with torch.no_grad():
                return model(x)
        def torch_fp16():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                return model(x)
        settings.append(("PyTorch FP32", torch_fp32, None, None))
        settings.append(("PyTorch FP16 (autocast)", torch_fp16, None, None))

        # TensorRT engines
        for prec, strongly in (("fp32", False), ("fp16", True)):
            onnx_path = Path(args.onnx_dir) / f"{run}_{prec}.onnx"
            engine_path = Path(args.engine_dir) / f"{run}_{prec}_b{batch}.engine"
            if not engine_path.exists():
                print(f"Building {engine_path.name} (first time takes 1-3 min)...")
                build_engine(onnx_path, engine_path, max_batch=batch, strongly_typed=strongly, image_size=size)
            runner = TRTRunner(engine_path)
            settings.append((f"TensorRT {prec.upper()}", lambda r=runner: r.enqueue(x), runner.stream, runner))

        for name, fn, stream, runner in settings:
            t = time_fn(fn, args.warmup, args.iters, stream)
            diff = ""
            if runner is not None:
                p = runner(x).softmax(1)[:, 1]
                diff = f"{(p - p_ref).abs().max().item():.2e}"
            row = {"setting": name, "batch": batch, "mean_ms": f"{t.mean():.3f}",
                   "p50_ms": f"{np.percentile(t, 50):.3f}", "p95_ms": f"{np.percentile(t, 95):.3f}",
                   "images_per_s": f"{batch * 1000 / t.mean():.1f}", "max_prob_diff_vs_fp32": diff}
            rows.append(row)
            print(f"  batch {batch:>2} | {name:<24} mean {t.mean():7.3f} ms | p95 {np.percentile(t, 95):7.3f} ms"
                  f" | {batch * 1000 / t.mean():8.1f} img/s | prob diff {diff or '-'}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()