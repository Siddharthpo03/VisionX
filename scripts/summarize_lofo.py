"""
Summarise leave-one-generator-out (LOFO) results into one table.

Reads, for every seed it finds:
  results/lofo_<Method>_s<seed>__ffpp_test.csv      (trained without <Method>)
  results/efficientnet_b0_all_s<seed>__ffpp_test.csv (baseline, trained on all 4)

For each held-out method it reports: baseline AUC on that method, AUC when
held out, the drop, and the average AUC on the three methods that were seen.
Multiple seeds are shown as mean ± std.

Usage (from the VisionX folder, venv active):
    python3 scripts/summarize_lofo.py
    python3 scripts/summarize_lofo.py --metric frame_auc
"""

import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def read_subsets(path):
    with open(path) as f:
        return {row["subset"]: row for row in csv.DictReader(f)}


def fmt(values):
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def mean_or_none(values):
    return statistics.mean(values) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--metric", default="video_auc", choices=["video_auc", "frame_auc"])
    parser.add_argument("--out", default="results/lofo_summary.csv")
    args = parser.parse_args()

    results = Path(args.results_dir)
    held = defaultdict(dict)      # method -> seed -> AUC on the held-out method
    seen = defaultdict(dict)      # method -> seed -> mean AUC on the 3 seen methods
    baseline = defaultdict(dict)  # method -> seed -> AUC from the all-methods model

    for path in sorted(results.glob("lofo_*_s*__ffpp_test.csv")):
        match = re.fullmatch(r"lofo_([A-Za-z0-9]+)_s(\d+)__ffpp_test\.csv", path.name)
        if not match or match.group(1) not in METHODS:
            continue
        method, seed = match.group(1), int(match.group(2))
        rows = read_subsets(path)
        held[method][seed] = float(rows[f"real+{method}"][args.metric])
        others = [float(rows[f"real+{m}"][args.metric]) for m in METHODS if m != method]
        seen[method][seed] = statistics.mean(others)

    for path in sorted(results.glob("efficientnet_b0_all_s*__ffpp_test.csv")):
        match = re.fullmatch(r"efficientnet_b0_all_s(\d+)__ffpp_test\.csv", path.name)
        if not match:
            continue
        seed = int(match.group(1))
        rows = read_subsets(path)
        for method in METHODS:
            baseline[method][seed] = float(rows[f"real+{method}"][args.metric])

    if not held:
        print(f"No LOFO result files found in {results}/")
        return

    header = ["held_out", "baseline_all4", "held_out_auc", "drop", "seen_methods_avg",
              "lofo_seeds", "baseline_seeds"]
    table = []
    for method in METHODS:
        h = list(held[method].values())
        b = list(baseline[method].values())
        s = list(seen[method].values())
        drop = None
        if h and b:
            drop = mean_or_none(b) - mean_or_none(h)
        table.append([
            method,
            fmt(b),
            fmt(h),
            f"{drop:+.3f}".replace("+", "-") if drop is not None and drop > 0 else
            (f"{-drop:+.3f}" if drop is not None else "-"),
            fmt(s),
            ",".join(str(k) for k in sorted(held[method])) or "-",
            ",".join(str(k) for k in sorted(baseline[method])) or "-",
        ])

    print(f"\nLeave-one-generator-out on FF++ test ({args.metric})\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in table:
        print("| " + " | ".join(row) + " |")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(table)
    print(f"\nSaved {out}")
    print("Note: 'drop' compares the mean held-out AUC with the mean baseline AUC; "
          "baseline seeds beyond 42 are needed for a matched comparison.")


if __name__ == "__main__":
    main()