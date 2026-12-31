"""
End-to-end real-time latency on real videos: decode -> MTCNN -> crop -> detector.

Same preprocessing as training (src/pipeline/extract_faces.py + dataset.py):
MTCNN(post_process=False, select_largest=True) on frames downscaled to max_side,
square crop x1.3 to 256 px, resize to 224, ImageNet normalisation.

Compares backends (PyTorch FP32 vs TensorRT FP16, batch 1) and face detection every
frame vs every N frames (the last box is reused in between). The first frames of each
video are warm-up and not counted.

Usage:
    python3 scripts/e2e_latency.py
    python3 scripts/e2e_latency.py --videos "/mnt/d/datasets/FaceForensics/original_sequences/youtube/c23/videos/*.mp4" --n_videos 5
Output: results/e2e_latency.csv
"""

import argparse
import csv
import glob
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from facenet_pytorch import MTCNN

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.export_onnx import load_model                           # noqa: E402
from src.deploy.trt_utils import TRTRunner                           # noqa: E402
from src.pipeline.dataset import IMAGENET_MEAN, IMAGENET_STD         # noqa: E402
from src.pipeline.extract_faces import square_crop                   # noqa: E402


def detect_one(mtcnn, frame, max_side):
    h, w = frame.shape[:2]
    factor = min(1.0, max_side / max(h, w))
    small = cv2.resize(frame, (int(w * factor), int(h * factor)), interpolation=cv2.INTER_AREA) \
        if factor < 1.0 else frame
    boxes, _ = mtcnn.detect(small)
    if boxes is None or len(boxes) == 0:
        return None
    return boxes[0] / factor


def make_preprocess(size, device):
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def preprocess(crop_rgb):
        t = torch.from_numpy(crop_rgb).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
        return (t - mean) / std
    return preprocess


def run_config(videos, backend_fn, mtcnn, preprocess, args, detect_every):
    stages = {"decode": [], "detect": [], "preprocess": [], "model": [], "total": []}
    resolutions, no_face = set(), 0
    for path in videos:
        cap = cv2.VideoCapture(path)
        last_box, n = None, 0
        while n < args.max_frames:
            t0 = time.perf_counter()
            ok, bgr = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t1 = time.perf_counter()

            if last_box is None or n % detect_every == 0:
                box = detect_one(mtcnn, frame, args.max_side)
                torch.cuda.synchronize()
                if box is not None:
                    last_box = box
            t2 = time.perf_counter()

            if last_box is None:
                no_face += 1
                n += 1
                continue
            crop = square_crop(frame, last_box, args.scale, args.crop_size)
            if crop is None:
                no_face += 1
                n += 1
                continue
            x = preprocess(crop)
            torch.cuda.synchronize()
            t3 = time.perf_counter()

            prob = torch.softmax(backend_fn(x), dim=1)[0, 1].item()   # .item() waits for the GPU
            t4 = time.perf_counter()

            if n >= args.warmup:
                for k, v in zip(stages, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
                    stages[k].append(v * 1000)
                resolutions.add(f"{frame.shape[1]}x{frame.shape[0]}")
            n += 1
        cap.release()
    return {k: np.array(v) for k, v in stages.items()}, resolutions, no_face, prob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/efficientnet_b0_all_s42.pt")
    parser.add_argument("--engine", default="checkpoints/trt/efficientnet_b0_all_s42_fp16_b1.engine")
    parser.add_argument("--videos", default="/mnt/d/datasets/FaceForensics/original_sequences/youtube/c23/videos/*.mp4")
    parser.add_argument("--n_videos", type=int, default=5)
    parser.add_argument("--max_frames", type=int, default=300, help="Frames per video")
    parser.add_argument("--warmup", type=int, default=10, help="Uncounted frames at the start of each video")
    parser.add_argument("--detect_every", type=int, nargs="+", default=[1, 5])
    parser.add_argument("--max_side", type=int, default=640)
    parser.add_argument("--scale", type=float, default=1.3)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--out", default="results/e2e_latency.csv")
    args = parser.parse_args()

    device = "cuda"
    torch.backends.cudnn.benchmark = True
    videos = sorted(glob.glob(args.videos))[:args.n_videos]
    if not videos:
        raise SystemExit(f"No videos match {args.videos}")
    print(f"{len(videos)} videos, up to {args.max_frames} frames each | GPU {torch.cuda.get_device_name(0)}")

    model, ckpt = load_model(args.checkpoint, device)
    size = ckpt.get("image_size", 224)
    runner = TRTRunner(args.engine)
    mtcnn = MTCNN(device=device, post_process=False, select_largest=True)
    preprocess = make_preprocess(size, device)

    def pytorch_fp32(x):
        with torch.no_grad():
            return model(x)

    backends = [("PyTorch FP32", pytorch_fp32), ("TensorRT FP16", lambda x: runner(x))]
    rows = []
    for name, fn in backends:
        for every in args.detect_every:
            stages, res, no_face, _ = run_config(videos, fn, mtcnn, preprocess, args, every)
            total = stages["total"]
            row = {"backend": name, "detect_every": every, "frames": len(total),
                   "decode_ms": f"{stages['decode'].mean():.2f}", "detect_ms": f"{stages['detect'].mean():.2f}",
                   "preprocess_ms": f"{stages['preprocess'].mean():.2f}", "model_ms": f"{stages['model'].mean():.2f}",
                   "total_ms": f"{total.mean():.2f}", "total_p95_ms": f"{np.percentile(total, 95):.2f}",
                   "fps": f"{1000 / total.mean():.1f}", "resolutions": " ".join(sorted(res)),
                   "frames_without_face": no_face}
            rows.append(row)
            print(f"{name:<14} detect every {every}: decode {row['decode_ms']} | detect {row['detect_ms']} | "
                  f"prep {row['preprocess_ms']} | model {row['model_ms']} | total {row['total_ms']} ms "
                  f"(p95 {row['total_p95_ms']}) -> {row['fps']} FPS")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()