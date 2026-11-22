import argparse
from pathlib import Path

import cv2
import torch
from facenet_pytorch import MTCNN
from tqdm import tqdm

def extract_faces_from_video(video_path, mtcnn, out_dir, video_idx, frame_stride=10, max_frames=30, margin=40):
    cap = cv2.VideoCapture(str(video_path))
    frame_idx = 0
    saved = 0

    while cap.isOpened() and saved < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_stride == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes, _ = mtcnn.detect(rgb)

            if boxes is not None and len(boxes) > 0:
                x1, y1, x2, y2, = boxes[0]
                h, w, _ = frame.shape
                x1 = max(0, int(x1) - margin)
                y1 = max(0, int(y1) - margin)
                x2 = max(w, int(x2) + margin)
                y2 = max(h, int(y2) + margin)

                face = frame[y1:y2, x1:x2]
                if face.size > 0:
                    out_path = out_dir / f"vid{video_idx:04d}_frame{frame_idx:05d}.jpg"
                    cv2.imwrite(str(out_path), face)
                    saved += 1

        frame_idx += 1
    cap.release()
    return saved   

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", required=True, help="Folder of input videos")
    parser.add_argument("--out_dir", required=True, help="Where to save cropped face images")
    parser.add_argument("--frame_stride", type=int, default=10)
    parser.add_argument("--max_frames", type=int, default=30)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    mtcnn = MTCNN(keep_all=False, device=device, post_process=False)

    video_dir = Path(args.video_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    video_files = sorted(list(video_dir.glob("*.mp4")) + list(video_dir.glob("*.avi")))
    print(f"Found {len(video_files)} Videos in {video_dir}")

    total_saved = 0
    for idx, video_path in enumerate(tqdm(video_files, desc="Extracting Faces")):
        saved = extract_faces_from_video(
            video_path, mtcnn, out_dir, idx,
            frame_stride=args.frame_stride, max_frames=args.max_frames
        )
        total_saved += saved
    print(f"Done. Saved {total_saved} Face Crops To {out_dir}")

if __name__ == "__main__":
    main()