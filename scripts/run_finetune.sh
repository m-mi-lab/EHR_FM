#!/bin/bash
set -uo pipefail
MODEL=${1:?usage: [FORCE=1] run_finetune.sh <model> <gpu>}
export CUDA_VISIBLE_DEVICES=${2:?usage: run_finetune.sh <model> <gpu>}
PY=${PYTHON:-python}
cd "$(dirname "$0")/.." || exit 1
CHECKPOINTS=$($PY -m src.config path checkpoints)

PRETRAINED=$CHECKPOINTS/${MODEL}_pretrain/best.pt
[ -f "$PRETRAINED" ] || { echo "FATAL: no pretrain checkpoint at $PRETRAINED"; exit 1; }
[ "$($PY -m src.training.pretrain_state "$MODEL")" = finished ] || { echo "FATAL: pretraining of $MODEL is not finished"; exit 1; }
FAILED=0
for TASK in $($PY -m src.config tasks); do
  if [ -f "$CHECKPOINTS/${MODEL}_ft/$TASK/result.json" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "skip $MODEL/$TASK (result exists, FORCE=1 redoes it)"
    continue
  fi
  echo "--- finetune $MODEL/$TASK $(date) ---"
  $PY -u -m src.training.finetune --model "$MODEL" --task "$TASK" || { echo "FINETUNE $MODEL/$TASK FAILED"; FAILED=1; }
done
echo "=== FINETUNES DONE $MODEL $(date) ==="
exit $FAILED
