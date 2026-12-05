#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/.env"
STAGES=(etl labels pretrain finetune sweeps experiments evaluation figures)
SKIPPED=""
ONLY=""
DRY_RUN=false

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

log_step() {
    echo ""
    echo "=============================================================================="
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] STEP: $*"
    echo "=============================================================================="
}

error() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ERROR: $*" >&2
    exit 1
}

run_cmd() {
    if [ "$DRY_RUN" = true ]; then
        log "[DRY-RUN] $*"
    else
        log "Running: $*"
        eval "$@"
    fi
}

show_help() {
    cat <<EOF
EHR missingness pipeline
Stages, in order: ${STAGES[*]}

Usage:
  ./run_pipeline.sh [options]

Options:
  --only <stage>     Run one stage only
  --skip-<stage>     Skip a stage, for example --skip-etl --skip-pretrain
  --dry-run          Print commands without executing
  --help             Show this help message

Stages:
  etl           MIMIC-IV -> MEDS -> tokens          scripts/MEDS_transforms/mimic/run.sh
  labels        task labels                         src.data.make_labels
  pretrain      pretrain every model                scripts/run_pretrain.sh
  finetune      fine-tune every model per task      scripts/run_finetune.sh
  sweeps        full-split removal sweeps           scripts/run_sweeps.sh
  experiments   sample, count model, tests on it    scripts/run_experiments.sh
  evaluation    statistics                          src.evaluation.stats_report
  figures       the figures of the report           src.figures

The stages up to experiments skip work whose output exists, so a rerun never overwrites a corpus, a label
file, a checkpoint or a prediction; the statistics and the figures are rebuilt. A stage that fails stops the run.
Locations and the interpreter are read from .env (see env.example); a value given on the command line wins:
  DATA_ROOT=/path/to/data ./run_pipeline.sh --only evaluation
Model sizes, training settings and the removal orders are the files of src/conf.
EOF
    exit 0
}

is_stage() {
    local s
    for s in "${STAGES[@]}"; do
        [ "$s" = "$1" ] && return 0
    done
    return 1
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --only)
            [ $# -ge 2 ] || error "--only needs a stage"
            is_stage "$2" || error "Unknown stage: $2. Use --help for usage."
            ONLY="$2"
            shift 2
            ;;
        --skip-*)
            is_stage "${1#--skip-}" || error "Unknown stage: ${1#--skip-}. Use --help for usage."
            SKIPPED="$SKIPPED ${1#--skip-}"
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --help|-h)
            show_help
            ;;
        *)
            error "Unknown option: $1. Use --help for usage."
            ;;
    esac
done

if [ -f "$ENV_FILE" ]; then
    log "Loading configuration from $ENV_FILE"
    given=$(export -p)
    set -a
    source "$ENV_FILE"
    set +a
    eval "$given"
else
    log "No .env file at $ENV_FILE: using environment variables and defaults"
fi

export PYTHON="${PYTHON:-python}"
export GPU0_MODELS="${GPU0_MODELS:-bilstms gpt2l mamba mistral gpt2s mistrals bilstm}"
export GPU1_MODELS="${GPU1_MODELS:-berts mambal gpt2 bertl mambas bert bilstml}"
LOG_DIR="${SCRIPT_DIR}/logs"
cd "$SCRIPT_DIR"

log "Configuration:"
log "  PYTHON:        ${PYTHON}"
log "  raw MIMIC-IV:  $($PYTHON -m src.config path mimic_raw)"
log "  data root:     $($PYTHON -m src.config path data_root)"
log "  predictions:   $($PYTHON -m src.config path predictions)"
log "  results:       $($PYTHON -m src.config path results)"
log "  GPU0_MODELS:   ${GPU0_MODELS}"
log "  GPU1_MODELS:   ${GPU1_MODELS}"

on_both_gpus() {
    local name=$1 script="$SCRIPT_DIR/scripts/$2"
    local first="s=0; for m in $GPU0_MODELS; do '$script' \$m 0 || s=1; done > '$LOG_DIR/${name}_gpu0.log' 2>&1; exit \$s"
    local second="s=0; for m in $GPU1_MODELS; do '$script' \$m 1 || s=1; done > '$LOG_DIR/${name}_gpu1.log' 2>&1; exit \$s"
    run_cmd "($first) & a=\$!; ($second) & b=\$!; status=0; wait \$a || status=1; wait \$b || status=1; [ \$status -eq 0 ]"
}

stage_etl() {
    run_cmd "'$SCRIPT_DIR/scripts/MEDS_transforms/mimic/run.sh' > '$LOG_DIR/etl.log' 2>&1"
}

stage_labels() {
    run_cmd "cd '$SCRIPT_DIR' && $PYTHON -m src.data.make_labels > '$LOG_DIR/labels.log' 2>&1"
}

stage_pretrain() {
    on_both_gpus pretrain run_pretrain.sh
}

stage_finetune() {
    on_both_gpus finetune run_finetune.sh
}

stage_sweeps() {
    on_both_gpus sweeps run_sweeps.sh
}

stage_experiments() {
    run_cmd "'$SCRIPT_DIR/scripts/run_experiments.sh'"
}

stage_evaluation() {
    run_cmd "cd '$SCRIPT_DIR' && nice $PYTHON -m src.evaluation.stats_report > '$LOG_DIR/stats_report.log' 2>&1"
}

stage_figures() {
    run_cmd "cd '$SCRIPT_DIR' && $PYTHON -m src.figures > '$LOG_DIR/figures.log' 2>&1"
}

[ "$DRY_RUN" = true ] || mkdir -p "$LOG_DIR"
for stage in "${STAGES[@]}"; do
    if [ -n "$ONLY" ] && [ "$stage" != "$ONLY" ]; then
        continue
    fi
    if [[ " $SKIPPED " == *" $stage "* ]]; then
        log_step "Skipping $stage (--skip-$stage)"
        continue
    fi
    log_step "$stage"
    "stage_$stage"
done

log_step "Pipeline complete"
