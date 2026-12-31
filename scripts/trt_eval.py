"""
Evaluate a TensorRT engine on a manifest split (same metrics and CSV format as evaluate.py).

Usage:
    python3 scripts/trt_eval.py --engine checkpoints/trt/efficientnet_b0_all_s42_fp16_b16.engine --manifest data/crops/ffpp
    python3 scripts/trt_eval.py --engine checkpoints/trt/efficientnet_b0_all_s42_fp16_b16.engine --manifest data/crops/celebdf
Output: results/<engine name>__<dataset>_<split>.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.deploy.trt_utils import TRTRunner                          # noqa: E402
from src.pipeline.dataset import DeepfakeFaceDataset                # noqa: E402
from src.pipeline.evaluate import compute_metrics, method_of        # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    runner = TRTRunner(args.engine)
    batch = runner.max_batch or 16
    ds = DeepfakeFaceDataset(args.manifest, split=args.split, image_size=args.image_size, return_video=True)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=args.num_workers, pin_memory=False)

    probs, labels, vids = [], [], []
    for images, y, v in tqdm(loader, desc="TensorRT"):
        logits = runner(images.cuda(non_blocking=True))
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu())
        labels.append(y)
        vids.append(v)
    probs, labels, vids = torch.cat(probs).numpy(), torch.cat(labels).numpy(), torch.cat(vids).numpy()

    methods = np.array([method_of(ds.video_ids[v]) for v in vids])
    results = [("all", compute_metrics(probs, labels, vids))]
    real_mask = labels == 0
    for m in sorted(set(methods[labels == 1])):
        mask = real_mask | (methods == m)
        results.append((f"real+{m}", compute_metrics(probs[mask], labels[mask], vids[mask])))

    print(f"\n{'subset':<28}{'frame AUC':>10}{'video AUC':>10}{'video acc':>10}{'videos':>8}")
    for name, r in results:
        print(f"{name:<28}{r['frame_auc']:>10.4f}{r['video_auc']:>10.4f}{r['video_acc']:>10.4f}{r['n_videos']:>8}")

    manifest = Path(args.manifest)
    dataset_name = manifest.stem if manifest.is_file() else manifest.name
    out = Path(f"results/{Path(args.engine).stem}__{dataset_name}_{args.split}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subset", "frame_auc", "video_auc", "frame_acc", "video_acc", "n_videos", "n_frames"])
        for name, r in results:
            w.writerow([name, f"{r['frame_auc']:.4f}", f"{r['video_auc']:.4f}", f"{r['frame_acc']:.4f}",
                        f"{r['video_acc']:.4f}", r["n_videos"], r["n_frames"]])
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()