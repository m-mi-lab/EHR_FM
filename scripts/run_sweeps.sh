#!/bin/bash
set -uo pipefail
MODEL=${1:?usage: run_sweeps.sh <model> <gpu>}
export CUDA_VISIBLE_DEVICES=${2:?usage: run_sweeps.sh <model> <gpu>}
PY=${PYTHON:-python}
cd "$(dirname "$0")/.." || exit 1
TASKS=$($PY -m src.config tasks)
FINETUNED=$($PY -m src.config path checkpoints)/${MODEL}_ft
SWEEPS=$($PY -m src.config path sweeps)/$MODEL

FAILED=0
for TASK in $TASKS; do
  if [ ! -f "$FINETUNED/$TASK/best.pt" ] || [ ! -f "$FINETUNED/$TASK/result.json" ]; then
    echo "$TASK: no finished fine-tune"; FAILED=1
  elif [ -f "$SWEEPS/$TASK.event.json" ]; then
    echo "skip $TASK (result exists)"
  else
    echo "--- sweep $MODEL/$TASK $(date) ---"
    $PY -u -m src.missingness.sweep --model "$MODEL" --task "$TASK" || { echo "SWEEP $MODEL/$TASK FAILED"; FAILED=1; }
  fi
done
echo "=== SWEEPS DONE $MODEL ($TASKS) $(date) ==="
exit $FAILED
