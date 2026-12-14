import argparse
from pathlib import Path

import cv2
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Folder to scan recursively for .mp4 files")
    args = parser.parse_args()

    videos = sorted(Path(args.root).rglob("*.mp4"))
    print(f"Found {len(videos)} videos under {args.root}")

    bad = []
    for path in tqdm(videos, desc="Checking"):
        cap = cv2.VideoCapture(str(path))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, _ = cap.read()
        if ok and frames > 1:
            # read a frame near the end to catch truncated files
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frames - 2))
            ok, _ = cap.read()
        cap.release()
        if not ok or frames <= 1:
            bad.append((path, frames))

    if bad:
        print(f"\n{len(bad)} problem videos:")
        for path, frames in bad:
            print(f"  {path}  (frames={frames})")
    else:
        print("\nAll videos open and read correctly.")


if __name__ == "__main__":
    main()