"""
Compare fused vs spatial-only vs FFT-only models on FF++ test (video AUC).

Reads results/*.csv written by evaluate.py:
  fused   LOFO:      lofo_<Method>_s<seed>__ffpp_test.csv
  variant LOFO:      lofo_<Method>_s<seed>_<variant>__ffpp_test.csv
  fused   in-domain: efficientnet_b0_all_s<seed>__ffpp_test.csv
  variant in-domain: abl_all_s<seed>_<variant>__ffpp_test.csv
Seeds that have no results yet are skipped; values are mean ± std over the seeds found.

Usage:
    python3 scripts/summarize_ablation.py              # seed 42
    python3 scripts/summarize_ablation.py --seeds 42 43 44
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
VARIANTS = ["fused", "spatial", "fft"]
RESULTS = Path("results")


def read_auc(path):
    """Return {subset: video_auc} for one results CSV, or None if it is missing."""
    if not path.exists():
        return None
    with open(path) as f:
        return {row["subset"]: float(row["video_auc"]) for row in csv.DictReader(f)}


def lofo_path(method, seed, variant):
    suffix = "" if variant == "fused" else f"_{variant}"
    return RESULTS / f"lofo_{method}_s{seed}{suffix}__ffpp_test.csv"


def indomain_path(seed, variant):
    if variant == "fused":
        return RESULTS / f"efficientnet_b0_all_s{seed}__ffpp_test.csv"
    return RESULTS / f"abl_all_s{seed}_{variant}__ffpp_test.csv"


def fmt(values):
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--out", default="results/ablation_summary.csv")
    args = parser.parse_args()

    # table[row][variant] = list of values over seeds
    rows = METHODS + ["Mean held-out", "In-domain (all 4)"]
    table = {r: {v: [] for v in VARIANTS} for r in rows}
    seeds_used = {v: set() for v in VARIANTS}

    for variant in VARIANTS:
        for seed in args.seeds:
            held = []
            for m in METHODS:
                res = read_auc(lofo_path(m, seed, variant))
                if res is None or f"real+{m}" not in res:
                    continue
                table[m][variant].append(res[f"real+{m}"])
                held.append(res[f"real+{m}"])
                seeds_used[variant].add(seed)
            if len(held) == len(METHODS):          # mean only over complete seeds
                table["Mean held-out"][variant].append(float(np.mean(held)))
            res = indomain_path(seed, variant)
            res = read_auc(res)
            if res is not None and "all" in res:
                table["In-domain (all 4)"][variant].append(res["all"])

    print("\nAblation on FF++ test (video AUC). LOFO rows = AUC on the held-out method.\n")
    print("| Test | " + " | ".join(VARIANTS) + " |")
    print("|---|" + "---|" * len(VARIANTS))
    for r in rows:
        print(f"| {r} | " + " | ".join(fmt(table[r][v]) for v in VARIANTS) + " |")
    for v in VARIANTS:
        print(f"  {v}: seeds found {sorted(seeds_used[v]) or 'none'}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test"] + [f"{v}_mean" for v in VARIANTS] + [f"{v}_std" for v in VARIANTS]
                        + [f"{v}_n" for v in VARIANTS])
        for r in rows:
            means, stds, ns = [], [], []
            for v in VARIANTS:
                vals = [x for x in table[r][v] if not math.isnan(x)]
                means.append(f"{np.mean(vals):.4f}" if vals else "")
                stds.append(f"{np.std(vals, ddof=1):.4f}" if len(vals) > 1 else "")
                ns.append(len(vals))
            writer.writerow([r] + means + stds + ns)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()