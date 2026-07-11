#!/usr/bin/env bash

## modules for Snellius, if needed
# module load 2023
# module load R/4.3.2-gfbf-2023a

set -euo pipefail

##############################################
## Arguments
##############################################
## Required:
##   $1 = analysis mode
##        pval        -> within-network p-value analysis
##        bf          -> within-network Bayes factor analysis
##        correlation -> within-network clinical correlation analysis
##        icc         -> within-network ICC / 1-ICC repeated-run analysis
##        bootstrap   -> DMN bootstrap robust-SD analysis
##
## Optional:
##   $2 = number of parallel jobs / cores
##        default: 1
##
## Optional:
##   $3 = directory containing pipeline-*_repetition-* folders
##        default: $INPUT_ROOT, then ./input/all_tsv
##############################################

##############################################
## Usage
##############################################
usage() {
  echo "Usage: bash ad_runner.sh <pval|bf|correlation|icc|bootstrap> [n_cores] [input_root]"
  echo
  echo "Examples:"
  echo "  bash ad_runner.sh pval 25"
  echo "  bash ad_runner.sh bf 25"
  echo "  bash ad_runner.sh correlation 25"
  echo "  bash ad_runner.sh icc 25"
  echo "  bash ad_runner.sh bootstrap 25 /path/to/all_tsv"
  echo
  echo "Defaults:"
  echo "  n_cores: 1"
  echo "  input_root: \$INPUT_ROOT, then ./input/all_tsv"
  echo "  OUTPUT_ROOT: ./output"
  echo
  echo "Scripts:"
  echo "  pval        -> ad_connectivity_within_v2.R"
  echo "  bf          -> ad_connectivity_within_bayes_v2.R"
  echo "  correlation -> ad_connectivity_within_cor_v2.R"
  echo "  icc         -> ad_connectivity_within_ICC_v2.R"
  echo "  bootstrap   -> ad_bootstrap_rsd.py"
  echo
  echo "Output layout:"
  echo "  output/<mode>/runs/"
  echo "  output/<mode>/logs/"
  echo "  output/<mode>/<merged_summary>.csv"
}

if [ $# -lt 1 ]; then
  usage
  exit 1
fi

MODE="$1"
N_CORES="${2:-1}"
INPUT_ROOT_ARG="${3:-}"

if ! [[ "$N_CORES" =~ ^[0-9]+$ ]] || [ "$N_CORES" -lt 1 ]; then
  echo "ERROR: n_cores must be a positive integer."
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$SCRIPT_DIR"

INPUT_ROOT="${INPUT_ROOT_ARG:-${INPUT_ROOT:-${ROOT_DIR}/input/all_tsv}}"
OUTPUT_ROOT="${ROOT_DIR}/output"

##############################################
## Mode-specific configuration
##############################################
case "$MODE" in
  pval)
    RSCRIPT="ad_connectivity_within_v2.R"
    RUN_LABEL="pval"
    MODE_OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_LABEL}"
    RUN_DIR="${MODE_OUTPUT_DIR}/runs"
    FINAL_OUT="${MODE_OUTPUT_DIR}/within_network_output_pval.csv"
    PER_RUN_OUT="within_network_output_summary.csv"
    INPUT_FILES=("oasis_subjects.csv" "atlas-Schaefer2018Combined_dseg.tsv")
    RUN_TYPE="per_repetition"
    ;;
  bf)
    RSCRIPT="ad_connectivity_within_bayes_v2.R"
    RUN_LABEL="bf"
    MODE_OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_LABEL}"
    RUN_DIR="${MODE_OUTPUT_DIR}/runs"
    FINAL_OUT="${MODE_OUTPUT_DIR}/within_network_output_bf.csv"
    PER_RUN_OUT="within_network_output_summary_bayes.csv"
    INPUT_FILES=("oasis_subjects.csv" "atlas-Schaefer2018Combined_dseg.tsv")
    RUN_TYPE="per_repetition"
    ;;
  correlation)
    RSCRIPT="ad_connectivity_within_cor_v2.R"
    RUN_LABEL="correlation"
    MODE_OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_LABEL}"
    RUN_DIR="${MODE_OUTPUT_DIR}/runs"
    FINAL_OUT="${MODE_OUTPUT_DIR}/within_network_output_correlation.csv"
    PER_RUN_OUT="within_network_correlation_AD_CN_ALL_INTER_summary.csv"
    INPUT_FILES=("oasis_subjects.csv" "atlas-Schaefer2018Combined_dseg.tsv")
    RUN_TYPE="per_repetition"
    ;;
  icc)
    RSCRIPT="ad_connectivity_within_ICC_v2.R"
    RUN_LABEL="icc"
    MODE_OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_LABEL}"
    RUN_DIR="${MODE_OUTPUT_DIR}/runs"
    FINAL_OUT="${MODE_OUTPUT_DIR}/within_network_output_icc.csv"
    PER_RUN_OUT="*_within_network_ICC_summary.csv"
    INPUT_FILES=("oasis_subjects.csv" "atlas-Schaefer2018Combined_dseg.tsv")
    RUN_TYPE="per_pipeline_family"
    ;;
  bootstrap)
    PYSCRIPT="ad_bootstrap_rsd.py"
    RUN_LABEL="bootstrap"
    MODE_OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_LABEL}"
    RUN_DIR="${MODE_OUTPUT_DIR}/runs"
    FINAL_OUT="${MODE_OUTPUT_DIR}/all_pipelines_bootstrap_summary.csv"
    INPUT_FILES=("oasis_subjects.csv" "atlas-Schaefer2018Combined_dseg.tsv")
    RUN_TYPE="python_bootstrap"
    ;;
  *)
    echo "ERROR: Unknown mode '$MODE'."
    usage
    exit 1
    ;;
esac

##############################################
## Sanity checks
##############################################
if [ "$RUN_TYPE" = "python_bootstrap" ]; then
  command -v python >/dev/null 2>&1 || {
    echo "ERROR: python not found in PATH."
    exit 1
  }
else
  command -v Rscript >/dev/null 2>&1 || {
    echo "ERROR: Rscript not found in PATH."
    exit 1
  }
fi

[ -d "$INPUT_ROOT" ] || {
  echo "ERROR: Cannot find input root: $INPUT_ROOT"
  exit 1
}

if [ "$RUN_TYPE" = "python_bootstrap" ]; then
  [ -f "${ROOT_DIR}/${PYSCRIPT}" ] || {
    echo "ERROR: Cannot find Python script: ${ROOT_DIR}/${PYSCRIPT}"
    exit 1
  }
else
  [ -f "${ROOT_DIR}/${RSCRIPT}" ] || {
    echo "ERROR: Cannot find R script: ${ROOT_DIR}/${RSCRIPT}"
    exit 1
  }
fi

for f in "${INPUT_FILES[@]}"; do
  [ -f "${ROOT_DIR}/${f}" ] || {
    echo "ERROR: Cannot find required input file beside script: ${ROOT_DIR}/${f}"
    exit 1
  }
done

##############################################
## Discover input pipeline folders
##############################################
echo "Input root: $INPUT_ROOT"
echo "Output root: $OUTPUT_ROOT"
echo "Mode: $MODE"
echo "Cores: $N_CORES"
echo
echo "Finding pipeline repetition folders..."

mapfile -t PIPELINE_DIRS < <(
  find "$INPUT_ROOT" -maxdepth 1 -type d -name "pipeline-*_repetition-*" -print | sort
)

N_FOLDERS="${#PIPELINE_DIRS[@]}"

if [ "$N_FOLDERS" -eq 0 ]; then
  echo "ERROR: no pipeline repetition folders found in $INPUT_ROOT"
  exit 1
fi

mapfile -t PIPELINE_PREFIXES < <(
  printf '%s\n' "${PIPELINE_DIRS[@]}" |
    xargs -n 1 basename |
    sed -E 's/_repetition-[0-9]+$//' |
    sort -u
)

mapfile -t PIPELINE_NAMES < <(
  printf '%s\n' "${PIPELINE_PREFIXES[@]}" |
    sed -E 's/^pipeline-//' |
    sort -u
)

N_PIPELINES="${#PIPELINE_PREFIXES[@]}"

echo "Total pipeline repetition folders: $N_FOLDERS"
echo "Unique pipeline families: $N_PIPELINES"
printf '  %s\n' "${PIPELINE_NAMES[@]}"

if [ "$N_FOLDERS" -ne 2500 ]; then
  echo "Warning: expected 2500 repetition folders, found $N_FOLDERS"
fi

if [ "$N_PIPELINES" -ne 25 ]; then
  echo "Warning: expected 25 pipeline families, found $N_PIPELINES"
fi

##############################################
## Setup output directories
##############################################
mkdir -p "$OUTPUT_ROOT" "$MODE_OUTPUT_DIR" "$RUN_DIR"

LOG_DIR="${MODE_OUTPUT_DIR}/logs"
mkdir -p "$LOG_DIR"

RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
WORK_DIR="${RUN_DIR}/${RUN_ID}"
mkdir -p "$WORK_DIR"

echo
echo "Working directory for this run:"
echo "  $WORK_DIR"

if [ "$RUN_TYPE" = "python_bootstrap" ]; then
  LOG_FILE="${LOG_DIR}/bootstrap.log"
  echo
  echo "Starting bootstrap analysis..."
  (
    cd "$ROOT_DIR"
    INPUT_ROOT="$INPUT_ROOT" \
    OUTPUT_ROOT="$MODE_OUTPUT_DIR" \
    N_CORES="$N_CORES" \
    python "${ROOT_DIR}/${PYSCRIPT}"
  ) > "$LOG_FILE" 2>&1

  [ -f "$FINAL_OUT" ] || {
    echo "ERROR: bootstrap summary was not created: $FINAL_OUT"
    echo "Check log: $LOG_FILE"
    exit 1
  }

  echo
  echo "Done."
  echo "Bootstrap output written under:"
  echo "  $MODE_OUTPUT_DIR"
  echo "Summary:"
  echo "  $FINAL_OUT"
  echo "Log:"
  echo "  $LOG_FILE"
  exit 0
fi

##############################################
## Helpers
##############################################
link_inputs() {
  local target_dir="$1"
  local f

  for f in "${INPUT_FILES[@]}"; do
    ln -sfn "${ROOT_DIR}/${f}" "${target_dir}/${f}"
  done
}

merge_csv_files() {
  local out="$1"
  shift
  local files=("$@")
  local f

  if [ "${#files[@]}" -eq 0 ]; then
    echo "ERROR: no CSV files found to merge into $out"
    exit 1
  fi

  mkdir -p "$(dirname "$out")"
  head -n 1 "${files[0]}" > "$out"

  for f in "${files[@]}"; do
    tail -n +2 "$f" >> "$out"
  done
}

wait_for_batch() {
  local pid
  local failed=0

  for pid in "$@"; do
    if ! wait "$pid"; then
      failed=1
    fi
  done

  if [ "$failed" -ne 0 ]; then
    echo "ERROR: one or more jobs failed. Check logs under: $LOG_DIR"
    exit 1
  fi
}

run_one_repetition() {
  local pipeline_dir="$1"
  local base
  local run_subdir
  local log_file

  base="$(basename "$pipeline_dir")"
  run_subdir="${WORK_DIR}/${base}"
  log_file="${LOG_DIR}/${base}.log"

  mkdir -p "$run_subdir"
  link_inputs "$run_subdir"

  echo "Processing [$MODE] $base"
  (
    cd "$run_subdir"
    Rscript "${ROOT_DIR}/${RSCRIPT}" "$pipeline_dir"
  ) > "$log_file" 2>&1
}

run_one_icc_family() {
  local pipeline_prefix="$1"
  local run_subdir="${WORK_DIR}/${pipeline_prefix}"
  local pipeline_name
  local log_file

  pipeline_name="${pipeline_prefix#pipeline-}"
  log_file="${LOG_DIR}/${pipeline_prefix}.log"

  mkdir -p "$run_subdir"
  link_inputs "$run_subdir"

  echo "Processing [icc] $pipeline_name"
  (
    cd "$run_subdir"
    Rscript "${ROOT_DIR}/${RSCRIPT}" "$pipeline_prefix" "$INPUT_ROOT"
  ) > "$log_file" 2>&1
}

##############################################
## Run analyses
##############################################
echo
echo "Starting ${MODE} analysis..."

pids=()

if [ "$RUN_TYPE" = "per_repetition" ]; then
  for pipeline_dir in "${PIPELINE_DIRS[@]}"; do
    run_one_repetition "$pipeline_dir" &
    pids+=("$!")

    if [ "${#pids[@]}" -ge "$N_CORES" ]; then
      wait_for_batch "${pids[@]}"
      pids=()
    fi
  done
else
  for pipeline_prefix in "${PIPELINE_PREFIXES[@]}"; do
    run_one_icc_family "$pipeline_prefix" &
    pids+=("$!")

    if [ "${#pids[@]}" -ge "$N_CORES" ]; then
      wait_for_batch "${pids[@]}"
      pids=()
    fi
  done
fi

if [ "${#pids[@]}" -gt 0 ]; then
  wait_for_batch "${pids[@]}"
fi

echo
echo "All ${MODE} analyses finished."

##############################################
## Merge outputs
##############################################
echo
echo "Merging ${MODE} summary CSV files..."

if [ "$MODE" = "icc" ]; then
  mapfile -t SUMMARY_FILES < <(
    find "$WORK_DIR" -type f -name "$PER_RUN_OUT" -print 2>/dev/null | sort
  )
else
  mapfile -t SUMMARY_FILES < <(
    find "$WORK_DIR" -type f -name "$PER_RUN_OUT" -print | sort
  )
fi

if [ "${#SUMMARY_FILES[@]}" -eq 0 ]; then
  echo "ERROR: no summary CSV files found for mode '$MODE'."
  echo "Check logs under: $LOG_DIR"
  exit 1
fi

echo "Found ${#SUMMARY_FILES[@]} summary CSV files."
merge_csv_files "$FINAL_OUT" "${SUMMARY_FILES[@]}"

echo
echo "Done."
echo "Merged output written to:"
echo "  $FINAL_OUT"
echo "Merged line count: $(wc -l < "$FINAL_OUT")"
