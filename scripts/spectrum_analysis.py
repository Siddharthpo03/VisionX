"""
Average frequency spectra of real and fake faces (FF++ test split).

For each class (real, and each fake method) it averages the log-magnitude FFT
spectrum of grayscale face crops, then shows how each fake method differs from
real faces, both as 2-D difference maps and as 1-D radial profiles
(low frequencies on the left, high on the right).

Outputs (results/figures/):
  spectra_diff.png    - mean real spectrum + (method - real) maps
  radial_profile.png  - radial (method - real) curves
  radial_profiles.csv - the curves as numbers

Usage:
    python3 scripts/spectrum_analysis.py
    python3 scripts/spectrum_analysis.py --per_class 3000 --split test
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def load_rows(manifest, split):
    mpath = Path(manifest)
    if mpath.is_dir():
        mpath = mpath / "manifest.csv"
    with open(mpath) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    return mpath.parent, rows


def resolve(path, base):
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return base / p


def log_spectrum(path, size):
    img = Image.open(path).convert("L")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float32) / 255.0
    f = np.fft.fftshift(np.fft.fft2(a))
    return np.log(np.abs(f) + 1e-8)


def radial_profile(spec):
    h, w = spec.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices(spec.shape)
    r = np.hypot(y - cy, x - cx).astype(int)
    rmax = min(cy, cx)
    sums = np.bincount(r.ravel(), spec.ravel())
    counts = np.bincount(r.ravel())
    return (sums / np.maximum(counts, 1))[:rmax]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/crops/ffpp")
    parser.add_argument("--split", default="test")
    parser.add_argument("--per_class", type=int, default=2000, help="Frames sampled per class")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", default="results/figures")
    args = parser.parse_args()

    base, rows = load_rows(args.manifest, args.split)
    groups = {"real": [r["path"] for r in rows if str(r["label"]) == "0"]}
    for m in METHODS:
        groups[m] = [r["path"] for r in rows if str(r["label"]) == "1" and r["method"] == m]

    rng = random.Random(args.seed)
    mean_spec, radial = {}, {}
    for name, paths in groups.items():
        if not paths:
            raise SystemExit(f"No frames found for {name} in split '{args.split}'")
        sample = rng.sample(paths, min(args.per_class, len(paths)))
        acc = np.zeros((args.size, args.size), dtype=np.float64)
        for p in sample:
            acc += log_spectrum(resolve(p, base), args.size)
        mean_spec[name] = acc / len(sample)
        radial[name] = radial_profile(mean_spec[name])
        print(f"{name:<15} {len(sample)} frames")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 2-D maps: real spectrum + difference of each method from real
    diffs = {m: mean_spec[m] - mean_spec["real"] for m in METHODS}
    vmax = np.percentile(np.abs(np.stack(list(diffs.values()))), 99)
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
    im = axes[0].imshow(mean_spec["real"], cmap="viridis")
    axes[0].set_title("Real: mean log spectrum")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    for ax, m in zip(axes[1:], METHODS):
        im = ax.imshow(diffs[m], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"{m} - real")
    fig.colorbar(im, ax=axes[1:].tolist(), fraction=0.015)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Average frequency spectra, FF++ c23 test faces (red = more energy than real)")
    fig.savefig(out / "spectra_diff.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 1-D radial profiles: method - real, low to high frequency
    n = len(radial["real"])
    freq = np.arange(n) / (n - 1)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m in METHODS:
        d = radial[m] - radial["real"]
        ax.plot(freq, d, label=m, linewidth=2.4 if m == "FaceSwap" else 1.4)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Normalised spatial frequency (0 = low, 1 = highest)")
    ax.set_ylabel("Mean log magnitude, fake - real")
    ax.set_title("Where in the spectrum each method differs from real faces")
    ax.legend()
    fig.savefig(out / "radial_profile.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    with open(out / "radial_profiles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["freq"] + ["real"] + [f"{m}_minus_real" for m in METHODS])
        for i in range(n):
            w.writerow([f"{freq[i]:.4f}", f"{radial['real'][i]:.5f}"]
                       + [f"{radial[m][i] - radial['real'][i]:.5f}" for m in METHODS])

    # Numeric summary: average difference in low / mid / high frequency bands
    print("\nMean (fake - real) log magnitude by frequency band:")
    print(f"{'method':<15}{'low 0-0.25':>12}{'mid 0.25-0.6':>14}{'high 0.6-1':>12}")
    for m in METHODS:
        d = radial[m] - radial["real"]
        low = d[freq < 0.25].mean()
        mid = d[(freq >= 0.25) & (freq < 0.6)].mean()
        high = d[freq >= 0.6].mean()
        print(f"{m:<15}{low:>12.4f}{mid:>14.4f}{high:>12.4f}")
    print(f"\nSaved figures to {out}/")


if __name__ == "__main__":
    main()