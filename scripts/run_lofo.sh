#!/usr/bin/env bash
# Leave-one-generator-out on FF++: train on 3 fake methods, test on all 4.
# Safe to re-run: finished runs are skipped, crashed runs resume from their last epoch.
# Usage (from the VisionX folder, venv active):  bash scripts/run_lofo.sh [seed]

SEED=${1:-42}
ALL="Deepfakes Face2Face FaceSwap NeuralTextures"
export HF_HUB_OFFLINE=1

for held in $ALL; do
  train=$(echo $ALL | tr ' ' '\n' | grep -vx "$held" | tr '\n' ' ')
  run="lofo_${held}_s${SEED}"
  echo "=== $run: holding out $held, training on: $train ==="

  for attempt in 1 2 3 4 5; do
    python3 -m src.pipeline.train --methods $train --epochs 10 --seed "$SEED" \
      --num_workers 2 --run_name "$run" --resume && break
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
done