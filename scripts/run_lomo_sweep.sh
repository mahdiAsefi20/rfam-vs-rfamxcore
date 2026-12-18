#!/usr/bin/env bash
# Four-fold leave-one-manipulation-out sweep (roadmap opportunity #1).
#
# Every fold trains on three FF++ manipulations and evaluates the fourth on
# the test split.  The hold-out is reported as lomo/* and is never the
# selection signal; selection stays val_auc (or val_ema_auc with the Phase B
# config).  Celeb-DF is not touched here.
#
# Usage:
#   PYTHON=/path/to/cuda/python scripts/run_lomo_sweep.sh
#   FOLDS="DF" PYTHON=... scripts/run_lomo_sweep.sh          # single fold
#   CONFIG=configs/rfam_core_freq_ema.yaml PYTHON=... \
#     scripts/run_lomo_sweep.sh                              # Phase B stack
#   RESUME=1 PYTHON=... scripts/run_lomo_sweep.sh            # continue last.pth
#
# The script refuses to start on a CPU-only interpreter unless ALLOW_CPU=1:
# a full fold is ~16 h on the reference RTX 3060.
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
CONFIG="${CONFIG:-configs/rfam_core_lomo.yaml}"
FOLDS="${FOLDS-DF F2F FS NT}"
RESUME="${RESUME:-0}"
ALLOW_CPU="${ALLOW_CPU:-0}"

# Keep the tmux/tee log useful: without this, Python block-buffers stdout when
# it is piped and progress lines only appear in ~8 KB chunks.
export PYTHONUNBUFFERED=1

if ! "$PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  if [ "$ALLOW_CPU" != "1" ]; then
    echo "error: $PYTHON has no CUDA device (set ALLOW_CPU=1 to override)" >&2
    exit 1
  fi
  echo "warning: running on CPU (ALLOW_CPU=1)" >&2
fi

mkdir -p runs

for fold in $FOLDS; do
  ckpt_dir="checkpoints/lomo_${fold}"
  log="runs/lomo_${fold}.log"
  args=(--config "$CONFIG")
  if [ "$RESUME" = "1" ] && [ -f "${ckpt_dir}/last.pth" ]; then
    args+=(--resume "${ckpt_dir}/last.pth")
  fi
  args+=(
    "dataset.holdout_manipulation=${fold}"
    "training.checkpoint_dir=${ckpt_dir}/"
    "mlflow.experiment_name=lomo_${fold}"
  )

  echo "[sweep] fold=${fold} config=${CONFIG} ckpt=${ckpt_dir} log=${log}"
  PYTHONPATH=src "$PYTHON" src/train.py "${args[@]}" 2>&1 | tee "$log"
done
