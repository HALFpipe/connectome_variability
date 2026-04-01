#!/usr/bin/env bash

# modules for snellius
module load 2023
module load R/4.3.2-gfbf-2023a

set -euo pipefail

ROOT_DIR="$(pwd)"

# how many parallel jobs to run
N=25

##############################################
## Configuration (correlation)
##############################################

RSCRIPT="connectivity_within_cor_v1.R"
TMP_DIR="all_within_network_cor_runs"
OUTPUTS=("within_network_correlation_AD_CN_ALL_INTER_summary.csv")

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

[ -f "${ROOT_DIR}/ad_final.csv" ] || { echo "ERROR: Cannot find ad_final.csv"; exit 1; }
[ -f "${ROOT_DIR}/cn_final.csv" ] || { echo "ERROR: Cannot find cn_final.csv"; exit 1; }
[ -f "${ROOT_DIR}/atlas-Schaefer2018Combined_dseg.tsv" ] || { echo "ERROR: Cannot find atlas TSV"; exit 1; }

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
  echo "Processing [cor] $d ..."

  base="$(basename "$d")"
  run_dir="${TMP_DIR}/${base}"
  mkdir -p "$run_dir"

  # symlink required inputs into the run dir
  ln -s "${ROOT_DIR}/ad_final.csv"                          "${run_dir}/" 2>/dev/null || true
  ln -s "${ROOT_DIR}/cn_final.csv"                          "${run_dir}/" 2>/dev/null || true
  ln -s "${ROOT_DIR}/atlas-Schaefer2018Combined_dseg.tsv"  "${run_dir}/" 2>/dev/null || true

  (
    cd "$run_dir"
    Rscript "${ROOT_DIR}/${RSCRIPT}" "${ROOT_DIR}/${base}"
  ) &

  (( ++i % N == 0 )) && wait
done

wait

##############################################
## Merge per-pipeline summaries
##############################################

for out in "${OUTPUTS[@]}"; do
  echo "Merging [cor] per-pipeline summaries into ${out} ..."

  files=$(find "$TMP_DIR" -name "$out" -print | sort || true)

  if [ -z "$files" ]; then
    echo "No ${out} files found in ${TMP_DIR}. Skipping."
    continue
  fi

  first_file=$(printf "%s\n" $files | head -n1)

  # header
  head -n 1 "$first_file" > "$out"

  # append rows
  for f in $files; do
    tail -n +2 "$f" >> "$out"
  done

  echo "Saved merged: $out"
done

##############################################
## Cleanup
##############################################

echo "Cleaning up temporary directory: ${TMP_DIR}"
rm -rf "$TMP_DIR"

echo "Done. [cor] connectivity correlation analysis completed successfully."