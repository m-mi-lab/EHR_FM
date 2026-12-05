#!/bin/bash
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
PY=${PYTHON:-python}
case "$PY" in */*) PY=$(cd "$ROOT" && cd "$(dirname "$PY")" && pwd)/$(basename "$PY") ;; esac
RAW=$(cd "$ROOT" && $PY -m src.config path mimic_raw)
OUT=$(cd "$ROOT" && $PY -m src.config path data_root)
[ -n "${MEDS_BIN:-}" ] && export PATH=$MEDS_BIN:$PATH
export POLARS_SKIP_CPU_CHECK=1 HYDRA_FULL_ERROR=1

if ls "$OUT"/eic/tokenization/event_seqs/{train,tuning,held_out}/*.parquet > /dev/null 2>&1; then
  echo "skip the conversion: $OUT/eic holds a tokenised corpus"
  exit 0
fi
for d in pre_MEDS MEDS eic; do
  if [ -e "$OUT/$d" ]; then
    echo "$OUT/$d exists: move it away first, this script never overwrites a corpus"
    exit 1
  fi
done
mkdir -p "$OUT/pre_MEDS" "$OUT/MEDS" "$OUT/eic"

export MIMICIV_RAW_DIR=$RAW
export MIMICIV_PRE_MEDS_DIR=$OUT/pre_MEDS
export MIMICIV_MEDS_EXTRACT_DIR=$OUT/MEDS
export EVENT_CONVERSION_CONFIG_FP=$HERE/configs/event_configs_seq.yaml

echo "=== [1/2] MEDS extract (80/10/10) $(date) ==="
cd "$HERE" || exit 1
$PY pre_MEDS.py input_dir=$RAW cohort_dir=$OUT/pre_MEDS || exit 1
MEDS_transform-runner "pipeline_config_fp=$HERE/configs/extract_MIMIC.yaml" || exit 1

echo "=== [2/2] tokenization $(date) ==="
export MEDS_DIR=$OUT/MEDS MODEL_DIR=$OUT/eic
MEDS_transform-runner "pipeline_config_fp=$HERE/configs/eic_config.yaml" || exit 1
echo "=== DONE $(date) ==="
