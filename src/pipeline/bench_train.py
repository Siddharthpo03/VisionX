import time

import torch
import torch.nn as nn

from src.models.detector import DeepfakeDetector


def bench(batch_size, image_size, steps=20, warmup=5):
    device = "cuda"
    model = DeepfakeDetector(pretrained=False).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    model.train()

    images = torch.randn(batch_size, 3, image_size, image_size, device=device)
    labels = torch.randint(0, 2, (batch_size,), device=device)

    torch.cuda.reset_peak_memory_stats()
    start = None
    for i in range(warmup + steps):
        if i == warmup:
            torch.cuda.synchronize()
            start = time.time()
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda"):
            loss = criterion(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()

    elapsed = time.time() - start
    img_per_s = batch_size * steps / elapsed
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    return img_per_s, peak_gb


def main():
    if not torch.cuda.is_available():
        print("CUDA not available")
        return
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    for image_size in (224, 160):
        for batch_size in (8, 16, 32):
            try:
                ips, peak = bench(batch_size, image_size)
                print(f"size={image_size} batch={batch_size}: "
                      f"{ips:.0f} img/s, peak {peak:.2f} GB")
            except torch.cuda.OutOfMemoryError:
                print(f"size={image_size} batch={batch_size}: OUT OF MEMORY")
            finally:
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()