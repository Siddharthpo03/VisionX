#!/usr/bin/env bash
# Move every run that used the buggy FFT branch (fused + fft variants) into archive_fftbug/.
# Spatial-only runs are kept: they never used the FFT branch.
# Usage: bash scripts/archive_fftbug.sh        (lists what will move, asks to confirm)

shopt -s nullglob
ARCH=archive_fftbug
files=(
  checkpoints/efficientnet_b0_all_s4[234].pt checkpoints/efficientnet_b0_all_s4[234]_last.pt checkpoints/efficientnet_b0_all_s4[234].done
  checkpoints/lofo_*_s4[234].pt checkpoints/lofo_*_s4[234]_last.pt checkpoints/lofo_*_s4[234].done
  checkpoints/*_fft.pt checkpoints/*_fft_last.pt checkpoints/*_fft.done
  results/efficientnet_b0_all_s4[234]__*.csv results/lofo_*_s4[234]__*.csv results/*_fft__*.csv
  results/lofo_summary.csv results/ablation_summary.csv
  logs/efficientnet_b0_all_s4[234].csv logs/lofo_*_s4[234].csv logs/*_fft.csv
)

echo "These ${#files[@]} files will move to $ARCH/:"
printf '  %s\n' "${files[@]}"
read -p "Continue? [y/N] " ok
[ "$ok" = "y" ] || { echo "Nothing moved."; exit 0; }

for f in "${files[@]}"; do
  mkdir -p "$ARCH/$(dirname "$f")"
  mv "$f" "$ARCH/$f"
done
echo "Moved ${#files[@]} files. Spatial-only runs left in place:"
ls checkpoints/*_spatial.done 2>/dev/null