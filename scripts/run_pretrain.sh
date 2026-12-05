#!/bin/bash
set -uo pipefail
MODEL=${1:?usage: [FORCE=1] [EXTRA_ARGS='--resume 1'] run_pretrain.sh <model> <gpu>}
export CUDA_VISIBLE_DEVICES=${2:?usage: run_pretrain.sh <model> <gpu>}
PY=${PYTHON:-python}
EXTRA_ARGS=${EXTRA_ARGS:-}
cd "$(dirname "$0")/.." || exit 1

GB=$($PY -m src.config pretrain_gpu_gb "$MODEL") || { echo "no settings for $MODEL in src/conf/model"; exit 1; }
if [ "${FORCE:-0}" != 1 ]; then
  case "$($PY -m src.training.pretrain_state "$MODEL")" in
    new) ;;
    finished) echo "skip $MODEL (pretraining finished, FORCE=1 redoes it)"; exit 0 ;;
    unfinished)
      if [[ " $EXTRA_ARGS " != *" --resume 1 "* ]]; then
        echo "skip $MODEL (pretraining not finished, EXTRA_ARGS='--resume 1' continues it, FORCE=1 starts it over)"
        exit 0
      fi ;;
    *) echo "skip $MODEL (its folder holds files that pretrain.py cannot continue, FORCE=1 starts over)"; exit 0 ;;
  esac
fi
while :; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" 2>/dev/null | head -1)
  [ -n "$FREE" ] && [ "$FREE" -ge $((GB * 1024)) ] && break
  echo "  waiting for $GB GB free on GPU $CUDA_VISIBLE_DEVICES (have $((FREE / 1024)) GB) $(date +%H:%M)"; sleep 60
done
echo "=== pretrain $MODEL $(date) ==="
$PY -u -m src.training.pretrain --model "$MODEL" $EXTRA_ARGS || { echo "PRETRAIN $MODEL FAILED"; exit 1; }
echo "=== $MODEL pretrain finished $(date) ==="
