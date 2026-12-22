"""
GPU stability test: runs a training-like load on random data for N minutes
and logs speed, temperature, clock and power every 30 seconds.

Use it to check a fix (new driver, cooling, power settings) without
risking a real experiment. If the GPU crashes, the last logged lines show
the conditions just before the crash, including nvidia-smi's own error.

Usage (from the VisionX folder, venv active):
    python3 scripts/gpu_stability_test.py --minutes 30 | tee logs/gpu_test.txt
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.detector import DeepfakeDetector


def gpu_stats():
    try:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        out = (result.stdout + result.stderr).strip()
        values = [v.strip() for v in out.split(",")]
        if len(values) != 4:
            return f"NVIDIA-SMI ERROR: {out or 'no output'} (exit code {result.returncode})"
        temp, clock, power, util = values
        return f"{temp} C | {clock} MHz | {power} W | {util}% util"
    except Exception as e:
        return f"NVIDIA-SMI FAILED TO RUN: {e}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--log_every", type=float, default=30, help="Seconds between log lines")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available")
        return

    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)} | running for {args.minutes:.0f} minutes", flush=True)
    print(f"Start: {time.strftime('%H:%M:%S')} | {gpu_stats()}", flush=True)

    model = DeepfakeDetector(pretrained=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler()
    images = torch.randn(args.batch_size, 3, 224, 224, device=device)
    labels = torch.randint(0, 2, (args.batch_size,), device=device)

    start = last = time.time()
    end = start + args.minutes * 60
    steps = window = 0
    while time.time() < end:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda"):
            loss = criterion(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        steps += 1
        window += 1

        if time.time() - last >= args.log_every:
            torch.cuda.synchronize()
            now = time.time()
            rate = window * args.batch_size / (now - last)
            print(f"[{(now - start) / 60:5.1f} min | {time.strftime('%H:%M:%S')}] "
                  f"{rate:6.0f} img/s | {gpu_stats()}", flush=True)
            last, window = now, 0

    torch.cuda.synchronize()
    print(f"PASSED: {args.minutes:.0f} minutes, {steps} steps, no GPU errors.", flush=True)


if __name__ == "__main__":
    main()