#!/usr/bin/env bash
# Ablation: spatial-only and FFT-only models, under leave-one-generator-out and in-domain.
# The fused model's results come from run_lofo.sh / run_seeds.sh (same settings).
# Safe to re-run: finished runs are skipped, crashed runs resume from their last epoch.
# Usage (from the VisionX folder, venv active):  bash scripts/run_ablation.sh [seed]

SEED=${1:-42}
ALL="Deepfakes Face2Face FaceSwap NeuralTextures"
VARIANTS="spatial fft"
export HF_HUB_OFFLINE=1

train_and_eval () {   # $1 = run name, $2 = variant, rest = --methods list (empty = all 4)
  run=$1; variant=$2; shift 2
  methods_arg=""
  [ $# -gt 0 ] && methods_arg="--methods $*"

  for attempt in 1 2 3 4 5; do
    python3 -m src.pipeline.train $methods_arg --variant "$variant" --epochs 10 \
      --seed "$SEED" --num_workers 2 --run_name "$run" --resume && break
    echo "!!! $run crashed (attempt $attempt). Waiting 60s, then resuming..."
    sleep 60
  done

  if [ -f "checkpoints/${run}.done" ]; then
    for attempt in 1 2 3; do
      python3 -m src.pipeline.evaluate --checkpoint "checkpoints/${run}.pt" \
        --manifest data/crops/ffpp --num_workers 2 && break
      echo "!!! Evaluation of $run crashed, retrying in 60s..."
      sleep 60
    done
  else
    echo "!!! $run did not finish after 5 attempts, skipping its evaluation."
  fi
}

for variant in $VARIANTS; do
  # Leave-one-generator-out: train on 3 methods, test on all 4
  for held in $ALL; do
    train=$(echo $ALL | tr ' ' '\n' | grep -vx "$held" | tr '\n' ' ')
    run="lofo_${held}_s${SEED}_${variant}"
    echo "=== $run: $variant only, holding out $held, training on: $train ==="
    train_and_eval "$run" "$variant" $train
  done

  # In-domain: train and test on all 4 methods
  run="abl_all_s${SEED}_${variant}"
  echo "=== $run: $variant only, in-domain (all 4 methods) ==="
  train_and_eval "$run" "$variant"
done