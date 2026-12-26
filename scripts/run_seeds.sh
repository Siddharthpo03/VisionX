#!/usr/bin/env bash
# In-domain baseline (all 4 FF++ methods) for one or more seeds.
# Safe to re-run: finished runs are skipped, crashed runs resume from their last epoch.
# Usage (from the VisionX folder, venv active):  bash scripts/run_seeds.sh 43 44

SEEDS=${@:-42}
export HF_HUB_OFFLINE=1

for SEED in $SEEDS; do
  run="efficientnet_b0_all_s${SEED}"
  echo "=== $run: in-domain baseline, all 4 methods ==="

  for attempt in 1 2 3 4 5; do
    python3 -m src.pipeline.train --epochs 10 --seed "$SEED" \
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