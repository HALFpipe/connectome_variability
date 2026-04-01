#!/usr/bin/env bash

## modules for snellius
#module load 2023
#module load R/4.3.2-gfbf-2023a

set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: bash run_connectivity.sh <within|between>"
  exit 1
fi

MODE="$1"
ROOT_DIR="$(pwd)"

# how many parallel jobs to run
N=25

##############################################
## Mode-specific configuration
##############################################

case "$MODE" in
  within)
    RSCRIPT="connectivity_within_v1.R"
    TMP_DIR="all_within_network_runs"
    OUTPUTS=("within_network_output_summary.csv")
    ;;
  between)
    RSCRIPT="connectivity_between_v1.R"
    TMP_DIR="all_between_network_runs"
    OUTPUTS=("between_network_output_summary.csv")
    ;;
  *)
    echo "ERROR: Unknown mode '$MODE'. Use 'within' or 'between'."
    exit 1
    ;;
esac

##############################################
## Sanity checks
##############################################

command -v Rscript >/dev/null 2>&1 || {
  echo "ERROR: Rscript not found in PATH."
  exit 1
}

[ -f "${ROOT_DIR}/${RSCRIPT}" ] || {
  echo "ERROR: Cannot find R script: ${RSCRIPT}"
  exit 1
}

##############################################
## Setup
##############################################

rm -rf "$TMP_DIR"
mkdir -p "$TMP_DIR"

for out in "${OUTPUTS[@]}"; do
  [ -f "$out" ] && rm "$out"
done

##############################################
## Run pipelines (parallel)
##############################################

i=0
for d in pipeline-*; do
    [ -d "$d" ] || continue
    echo "Processing [$MODE] $d ..."

    base="$(basename "$d")"
    run_dir="${TMP_DIR}/${base}"
    mkdir -p "$run_dir"

    # symlink required inputs into the run dir
    ln -s "${ROOT_DIR}/AD_subjects_QCpair.csv"              "${run_dir}/" 2>/dev/null || true
    ln -s "${ROOT_DIR}/CN_matched_subjects_QCpair.csv"      "${run_dir}/" 2>/dev/null || true
    ln -s "${ROOT_DIR}/atlas-Schaefer2018Combined_dseg.tsv" "${run_dir}/" 2>/dev/null || true

    (
        cd "$run_dir"
        Rscript "${ROOT_DIR}/${RSCRIPT}" "${ROOT_DIR}/${base}"
    ) &

    (( ++i % N == 0 )) && wait
done

wait

echo "Done. [$MODE] connectivity analysis completed successfully."
