import time

import torch

from src.models.detector import DeepfakeDetector


def measure(model, x, device, use_amp, steps, warmup):
    times = []
    with torch.no_grad():
        for i in range(warmup + steps):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            # autocast keeps the FFT in FP32 and runs the convs in FP16
            with torch.autocast(device_type=device, enabled=use_amp):
                model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - start) * 1000)
    times.sort()
    mean = sum(times) / len(times)
    p50 = times[len(times) // 2]
    p95 = times[int(len(times) * 0.95)]
    return mean, p50, p95


def main():
    if not torch.cuda.is_available():
        print("CUDA not available")
        return
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # (label, device, use_amp, batch, steps, warmup)
    configs = [
        ("CPU  FP32 batch=1", "cpu", False, 1, 20, 3),
        ("GPU  FP32 batch=1", "cuda", False, 1, 100, 20),
        ("GPU  FP16 batch=1", "cuda", True, 1, 100, 20),
        ("GPU  FP16 batch=16", "cuda", True, 16, 50, 10),
    ]

    # weights don't affect speed, so skip the pretrained download
    model = DeepfakeDetector(pretrained=False).eval()

    for label, device, use_amp, batch, steps, warmup in configs:
        model.to(device)
        x = torch.randn(batch, 3, 224, 224, device=device)
        mean, p50, p95 = measure(model, x, device, use_amp, steps, warmup)
        fps = batch * 1000 / mean
        print(f"{label:<20} mean {mean:7.1f} ms | p50 {p50:7.1f} | "
              f"p95 {p95:7.1f} | {fps:7.1f} img/s")


if __name__ == "__main__":
    main()