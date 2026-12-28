"""
Evaluate a checkpoint on a manifest split, at frame level and video level.

Video score = mean of its frame "fake" probabilities.
Also reports each fake method separately (real videos + that method's fakes).
The model variant (fused / spatial / fft) is read from the checkpoint;
older checkpoints without it are treated as "fused".

Usage:
    python3 -m src.pipeline.evaluate --checkpoint checkpoints/<run>.pt --manifest data/crops/ffpp
    python3 -m src.pipeline.evaluate --checkpoint checkpoints/<run>.pt --manifest data/crops/celebdf
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.detector import DeepfakeDetector
from src.pipeline.dataset import DeepfakeFaceDataset


@torch.no_grad()
def predict(model, loader, device):
    """Return fake-probabilities, labels and video indices for every frame."""
    model.eval()
    probs, labels, vids = [], [], []
    for images, y, v in tqdm(loader, desc="Predicting", leave=False):
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        probs.append(torch.softmax(outputs.float(), dim=1)[:, 1].cpu())
        labels.append(y)
        vids.append(v)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy(), torch.cat(vids).numpy()


def safe_auc(labels, scores):
    """AUC is undefined with only one class present."""
    return float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else float("nan")


def compute_metrics(probs, labels, vids):
    per_video = defaultdict(list)
    video_label = {}
    for p, l, v in zip(probs, labels, vids):
        per_video[v].append(p)
        video_label[v] = l
    v_ids = sorted(per_video)
    v_probs = np.array([np.mean(per_video[v]) for v in v_ids])
    v_labels = np.array([video_label[v] for v in v_ids])

    return {
        "frame_auc": safe_auc(labels, probs),
        "video_auc": safe_auc(v_labels, v_probs),
        "frame_acc": float(accuracy_score(labels, probs > 0.5)),
        "video_acc": float(accuracy_score(v_labels, v_probs > 0.5)),
        "n_videos": len(v_ids),
        "n_frames": len(labels),
    }


def method_of(video_id):
    # video ids look like original_000, Deepfakes_000_003, Celeb-synthesis_id0_id1_0000
    return video_id.split("_")[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True, help="manifest.csv or its folder")
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--out", default=None, help="Results CSV (default: results/<run>__<dataset>.csv)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    image_size = ckpt.get("image_size", 224)
    variant = ckpt.get("variant", "fused")
    run_name = ckpt.get("run_name", Path(args.checkpoint).stem)
    print(f"Checkpoint: {run_name} | backbone={ckpt['backbone']} | variant={variant} | "
          f"trained on fakes={ckpt.get('methods') or 'all'} | best val video AUC={ckpt.get('val_video_auc')}")

    model = DeepfakeDetector(backbone_name=ckpt["backbone"], pretrained=False,
                             variant=variant).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    ds = DeepfakeFaceDataset(args.manifest, split=args.split, image_size=image_size,
                             return_video=True)
    # pin_memory is off: under WSL, page-locked RAM is limited and pinning can fail
    # with "CUDA error: out of memory"; evaluation is short, so the speed cost is tiny.
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=False)

    probs, labels, vids = predict(model, loader, device)
    video_names = np.array([ds.video_ids[v] for v in vids])
    methods = np.array([method_of(name) for name in video_names])

    results = [("all", compute_metrics(probs, labels, vids))]
    real_mask = labels == 0
    for m in sorted(set(methods[labels == 1])):
        mask = real_mask | (methods == m)
        results.append((f"real+{m}", compute_metrics(probs[mask], labels[mask], vids[mask])))

    print(f"\n{'subset':<28}{'frame AUC':>10}{'video AUC':>10}{'video acc':>10}{'videos':>8}")
    for name, r in results:
        print(f"{name:<28}{r['frame_auc']:>10.4f}{r['video_auc']:>10.4f}"
              f"{r['video_acc']:>10.4f}{r['n_videos']:>8}")

    dataset_name = Path(args.manifest).stem if Path(args.manifest).is_file() else Path(args.manifest).name
    out = Path(args.out or f"results/{run_name}__{dataset_name}_{args.split}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subset", "frame_auc", "video_auc", "frame_acc", "video_acc",
                         "n_videos", "n_frames"])
        for name, r in results:
            writer.writerow([name, f"{r['frame_auc']:.4f}", f"{r['video_auc']:.4f}",
                             f"{r['frame_acc']:.4f}", f"{r['video_acc']:.4f}",
                             r["n_videos"], r["n_frames"]])
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
    