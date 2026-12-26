"""
Train the detector on the FF++ manifest.

- Balanced sampling: real and fake frames are drawn equally often.
- Validation every epoch on the official val split, at video level.
- Best checkpoint chosen by val video AUC.
- --methods trains on a subset of fake methods (leave-one-generator-out);
  validation uses the same subset, so the held-out method is never seen.
- --variant picks the model: fused (spatial + FFT, the main model),
  spatial (EfficientNet only) or fft (FFT branch only) for the ablation.
- Crash-safe: <run>_last.pt is saved every epoch. With --resume, a crashed run
  continues from its last finished epoch, and a finished run (<run>.done) is skipped.

Usage:
    python3 -m src.pipeline.train --manifest data/crops/ffpp --epochs 10
    python3 -m src.pipeline.train --methods Deepfakes Face2Face FaceSwap --resume
    python3 -m src.pipeline.train --variant spatial --methods Deepfakes Face2Face FaceSwap --resume
"""

import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.models.detector import VARIANTS, DeepfakeDetector
from src.pipeline.dataset import DeepfakeFaceDataset
from src.pipeline.evaluate import compute_metrics, predict

LOG_HEADER = ["epoch", "train_loss", "train_acc", "val_frame_auc",
              "val_video_auc", "val_video_acc", "lr", "seconds"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, enabled=(device == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/crops/ffpp")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="Fake methods to train on (default: all in the manifest)")
    parser.add_argument("--variant", default="fused", choices=VARIANTS,
                        help="fused = spatial + FFT (main model); spatial / fft = ablation")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--backbone", default="efficientnet_b0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_split", default="val", help="Use 'test' only for quick smoke tests")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--log_dir", default="logs")
    parser.add_argument("--resume", action="store_true",
                        help="Continue a crashed run; skip a run that already finished")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    methods_tag = "all" if args.methods is None else "+".join(args.methods)
    # "fused" keeps the original naming so earlier runs and results still match.
    variant_tag = "" if args.variant == "fused" else f"_{args.variant}"
    run_name = args.run_name or f"{args.backbone}_{methods_tag}_s{args.seed}{variant_tag}"

    ckpt_dir = Path(args.checkpoint_dir)
    log_dir = Path(args.log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.pt"        # best epoch (used for evaluation)
    last_path = ckpt_dir / f"{run_name}_last.pt"   # latest epoch (used for resuming)
    done_path = ckpt_dir / f"{run_name}.done"      # marker: run finished all epochs
    log_path = log_dir / f"{run_name}.csv"

    if args.resume and done_path.exists():
        print(f"{run_name} already finished ({done_path.read_text().strip()}), skipping.")
        return
    if not args.resume and done_path.exists():
        done_path.unlink()

    set_seed(args.seed)
    print(f"Run: {run_name} | variant: {args.variant} | device: {device}")

    train_ds = DeepfakeFaceDataset(args.manifest, split="train", image_size=args.image_size,
                                   methods=args.methods)
    val_ds = DeepfakeFaceDataset(args.manifest, split=args.val_split, image_size=args.image_size,
                                 methods=args.methods, return_video=True)

    sampler = WeightedRandomSampler(train_ds.sample_weights(), num_samples=len(train_ds),
                                    replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    model = DeepfakeDetector(backbone_name=args.backbone, variant=args.variant).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params / 1e6:.2f} M")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    start_epoch, best_auc = 1, -1.0
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = state["epoch"] + 1
        best_auc = state["best_auc"]
        set_seed(args.seed + start_epoch)  # fresh randomness for the remaining epochs
        print(f"Resuming {run_name} from epoch {start_epoch} (best val video AUC so far {best_auc:.4f})")
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(LOG_HEADER)

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer,
                                                scaler, device)
        probs, labels, vids = predict(model, val_loader, device)
        val = compute_metrics(probs, labels, vids)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        elapsed = time.time() - start

        print(f"Epoch {epoch}/{args.epochs} | loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val frame AUC {val['frame_auc']:.4f} video AUC {val['video_auc']:.4f} "
              f"video acc {val['video_acc']:.4f} | {elapsed:.0f}s")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.4f}", f"{train_acc:.4f}",
                                    f"{val['frame_auc']:.4f}", f"{val['video_auc']:.4f}",
                                    f"{val['video_acc']:.4f}", f"{lr:.2e}", f"{elapsed:.0f}"])

        score = val["video_auc"]
        if not math.isnan(score) and score > best_auc:
            best_auc = score
            torch.save({
                "model_state_dict": model.state_dict(),
                "backbone": args.backbone,
                "variant": args.variant,
                "image_size": args.image_size,
                "methods": args.methods,
                "seed": args.seed,
                "epoch": epoch,
                "run_name": run_name,
                "val_video_auc": val["video_auc"],
                "val_frame_auc": val["frame_auc"],
            }, ckpt_path)
            print(f"  -> saved best checkpoint to {ckpt_path}")

        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "best_auc": best_auc,
        }, last_path)

    done_path.write_text(f"best_val_video_auc={best_auc:.4f}\n")
    print(f"Done. Best val video AUC: {best_auc:.4f} | log: {log_path}")


if __name__ == "__main__":
    main()