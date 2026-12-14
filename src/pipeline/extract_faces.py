"""
Extract face crops from FaceForensics++ or Celeb-DF v2 videos and write a manifest.

- Samples frames evenly across each video.
- Runs MTCNN on batches of frames (on a downscaled copy for speed).
- Saves one folder of crops per video, so splits can be made at video level.
- Writes manifest.csv: path, video_id, label (0 real, 1 fake), method, split.
- Safe to re-run: finished videos are skipped, half-finished ones are redone.
"""

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN
from tqdm import tqdm

FFPP_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


# ---------------------------------------------------------------- video lists

def ffpp_split_lookup(root):
    """Map each FF++ source id (e.g. '953') to 'train', 'val' or 'test'."""
    lookup = {}
    for split in ("train", "val", "test"):
        with open(root / f"{split}.json") as f:
            for a, b in json.load(f):
                lookup[a] = split
                lookup[b] = split
    return lookup


def list_ffpp(root, compression, methods):
    lookup = ffpp_split_lookup(root)
    items = []

    orig_dir = root / "original_sequences" / "youtube" / compression / "videos"
    for path in sorted(orig_dir.glob("*.mp4")):
        vid = path.stem
        if vid in lookup:
            items.append(dict(path=path, video_id=f"original_{vid}", label=0,
                              method="original", split=lookup[vid]))

    for method in methods:
        fake_dir = root / "manipulated_sequences" / method / compression / "videos"
        for path in sorted(fake_dir.glob("*.mp4")):
            target = path.stem.split("_")[0]  # 000_003 -> target 000
            if target in lookup:
                items.append(dict(path=path, video_id=f"{method}_{path.stem}", label=1,
                                  method=method, split=lookup[target]))
    return items


def list_celebdf(root):
    """Celeb-DF v2 official test list only (used as unseen test data)."""
    items = []
    with open(root / "List_of_testing_videos.txt") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            rel = parts[1]
            folder = rel.split("/")[0]
            path = root / rel
            if not path.exists():
                print(f"WARNING: missing {path}")
                continue
            label = 1 if folder == "Celeb-synthesis" else 0
            items.append(dict(path=path, video_id=f"{folder}_{Path(rel).stem}", label=label,
                              method=folder, split="test"))
    return items


# ------------------------------------------------------------ frame handling

def read_frames(path, n_frames):
    """Read n_frames evenly spaced frames (RGB). Skipped frames are grabbed, not decoded."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return [], []

    wanted = set(np.linspace(0, total - 1, num=min(n_frames, total), dtype=int).tolist())
    frames, indices = [], []
    for idx in range(max(wanted) + 1):
        if idx in wanted:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            indices.append(idx)
        elif not cap.grab():
            break
    cap.release()
    return frames, indices


def detect_boxes(mtcnn, frames, batch_size, max_side):
    """Batched MTCNN on downscaled frames; boxes are returned in full-resolution coordinates."""
    h, w = frames[0].shape[:2]
    factor = min(1.0, max_side / max(h, w))
    if factor < 1.0:
        size = (int(w * factor), int(h * factor))
        small = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames]
    else:
        small = frames

    boxes = []
    for i in range(0, len(small), batch_size):
        batch_boxes, _ = mtcnn.detect(small[i:i + batch_size])
        for b in batch_boxes:
            boxes.append(None if b is None or len(b) == 0 else b[0] / factor)
    return boxes


def square_crop(frame, box, scale, size):
    """Square crop around the face, enlarged by `scale`, resized to size x size."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * scale
    left, top = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    right, bottom = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["ffpp", "celebdf"])
    parser.add_argument("--root", required=True, help="Dataset root on disk")
    parser.add_argument("--out_dir", default="data/crops")
    parser.add_argument("--frames", type=int, default=20, help="Frames sampled per video")
    parser.add_argument("--size", type=int, default=256, help="Saved crop size in pixels")
    parser.add_argument("--scale", type=float, default=1.3, help="Crop enlargement around the face")
    parser.add_argument("--ext", default="png", choices=["png", "jpg"],
                        help="png is lossless, so it adds no extra compression artifacts")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_side", type=int, default=640, help="Downscale frames for detection")
    parser.add_argument("--compression", default="c23")
    parser.add_argument("--methods", nargs="+", default=FFPP_METHODS)
    parser.add_argument("--limit", type=int, default=0, help="Max videos per method (0 = all)")
    args = parser.parse_args()

    root = Path(args.root)
    out_root = Path(args.out_dir) / args.dataset
    out_root.mkdir(parents=True, exist_ok=True)

    if args.dataset == "ffpp":
        items = list_ffpp(root, args.compression, args.methods)
    else:
        items = list_celebdf(root)

    if args.limit:
        per_method = defaultdict(int)
        limited = []
        for item in items:
            if per_method[item["method"]] < args.limit:
                limited.append(item)
                per_method[item["method"]] += 1
        items = limited

    print(f"{len(items)} videos to process: {dict(Counter(i['method'] for i in items))}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    mtcnn = MTCNN(device=device, post_process=False, select_largest=True)

    rows = []
    stats = Counter()
    for item in tqdm(items, desc="Extracting"):
        vdir = out_root / item["method"] / item["video_id"]
        tmp = vdir.with_name(vdir.name + ".tmp")

        if vdir.exists():
            files = sorted(vdir.glob(f"*.{args.ext}"))
            stats["already_done"] += 1
        else:
            if tmp.exists():
                shutil.rmtree(tmp)  # leftover from an interrupted run
            frames, indices = read_frames(item["path"], args.frames)
            if not frames:
                stats["unreadable"] += 1
                continue

            boxes = detect_boxes(mtcnn, frames, args.batch_size, args.max_side)
            tmp.mkdir(parents=True)
            for frame, idx, box in zip(frames, indices, boxes):
                if box is None:
                    stats["frames_no_face"] += 1
                    continue
                crop = square_crop(frame, box, args.scale, args.size)
                if crop is None:
                    stats["frames_no_face"] += 1
                    continue
                cv2.imwrite(str(tmp / f"{idx:05d}.{args.ext}"),
                            cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            tmp.rename(vdir)  # only finished videos get their final name
            files = sorted(vdir.glob(f"*.{args.ext}"))
            stats["processed"] += 1

        if not files:
            stats["videos_no_face"] += 1
        for f in files:
            rows.append([str(f.relative_to(out_root)), item["video_id"],
                         item["label"], item["method"], item["split"]])

    manifest = out_root / "manifest.csv"
    with open(manifest, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "video_id", "label", "method", "split"])
        writer.writerows(rows)

    print(f"\nDone. {dict(stats)}")
    print(f"Manifest: {manifest} ({len(rows)} crops)")
    summary = Counter((r[4], "fake" if r[2] == 1 else "real") for r in rows)
    for (split, kind), n in sorted(summary.items()):
        print(f"  {split:<5} {kind}: {n} crops")


if __name__ == "__main__":
    main()