#!/bin/bash
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
: "${GPU0_MODELS:?set GPU0_MODELS and GPU1_MODELS, the models to run on each GPU (see env.example)}" "${GPU1_MODELS:?}"
TASKS=$($PY -m src.config tasks)
GPU0_LIST=${GPU0_MODELS// /,}
GPU1_LIST=${GPU1_MODELS// /,}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=4
mkdir -p logs

all_done() {
  local status=0 pid
  for pid in "$@"; do wait "$pid" || status=1; done
  return $status
}

on_both_gpus() {
  local name=$1 module=$2 step=${3:-}
  CUDA_VISIBLE_DEVICES=0 $PY -m "$module" $step "$GPU0_LIST" > "logs/${name}_gpu0.log" 2>&1 &
  local first=$!
  CUDA_VISIBLE_DEVICES=1 $PY -m "$module" $step "$GPU1_LIST" > "logs/${name}_gpu1.log" 2>&1 &
  all_done $first $!
}

$PY -m src.experiments.sample --make > logs/sample.log 2>&1
CUDA_VISIBLE_DEVICES= $PY -m src.experiments.count_model --task all --n_jobs 16 > logs/count_model.log 2>&1
PIDS=()
for t in $TASKS; do
  CUDA_VISIBLE_DEVICES= nice $PY -m src.experiments.count_model_removal "$t" > "logs/count_model_removal_$t.log" 2>&1 &
  PIDS+=($!)
  CUDA_VISIBLE_DEVICES= nice $PY -m src.experiments.refilled_predictions prep "$t" > "logs/refilled_prep_$t.log" 2>&1 &
  PIDS+=($!)
done
all_done "${PIDS[@]}"
on_both_gpus paired src.experiments.paired_predictions
on_both_gpus refilled src.experiments.refilled_predictions score
on_both_gpus prefix src.experiments.prefix_test
for t in $TASKS; do
  $PY -m src.config window_length_runs | while read -r m lengths; do
    CUDA_VISIBLE_DEVICES=0 $PY -m src.experiments.window_length "$m" "$t" "$lengths" < /dev/null
  done
done > logs/window_length.log 2>&1
