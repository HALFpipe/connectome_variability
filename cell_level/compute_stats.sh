#!/bin/bash
#SBATCH --job-name=stats
#SBATCH --output=stats.%j.txt
#SBATCH --time=0:45:00 #verified (for the three datasets)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --partition=genoa

set -e
set -x

eval "$(micromamba shell hook --shell bash)"
micromamba activate stats

SCRATCH="/scratch-shared/${USER}"

# sbatch compute_stats.sh       every repetition, into results/
# sbatch compute_stats.sh qc    without the repetitions that failed automated
#                               QC, into results_qc/, so both sets are kept.
#                               Datasets without an exclusions file are skipped.
MODE="${1:-full}"
case "${MODE}" in
    full) OUTPUT_DIR="${SCRATCH}/results" ;;
    qc) OUTPUT_DIR="${SCRATCH}/results_qc" ;;
    *) echo "Unknown mode '${MODE}': use 'full' or 'qc'" >&2; exit 1 ;;
esac

cd "${SCRATCH}"
mkdir --parents "${OUTPUT_DIR}"

# "<input file>:<dataset name>:[<subject file>]:[<exclusions file>]".  The
# dataset name prefixes the output <name>_stats.nc.  The subject file, when
# given, is a text list of the subject IDs to keep -- ds000030 is restricted to
# the 38 SCZ and 91 HC subjects that enter the analysis, and that list lives in
# its own file rather than here.  The exclusions file lists the (subject,
# repetition) pairs that failed automated QC; only the qc mode reads it.

DATASETS=(
    "ds_fm25_2.nc:4subs::"
    "oasis.nc:OASIS-3::exclusions-oasis.tsv"
    "ds000030.nc:CNP:CNP_subjects.txt:exclusions-ds000030.tsv"
)

for entry in "${DATASETS[@]}"; do
    IFS=":" read -r file name subjects exclusions <<< "${entry}"

    if [[ "${MODE}" == "qc" && -z "${exclusions}" ]]; then
        echo "No exclusions for ${name}, so nothing to recompute in qc mode"
        continue
    fi

    options=(
        "${SCRATCH}/${file}"
        --output-dir "${OUTPUT_DIR}"
        --dataset-name "${name}"
        --use-dask
        --n-workers 8
    )
    if [[ -n "${subjects}" ]]; then
        options+=(--subjects "${SCRATCH}/${subjects}")
    fi
    if [[ "${MODE}" == "qc" ]]; then
        options+=(--exclusions "${SCRATCH}/${exclusions}")
    fi

    python -u compute_stats_xarray.py "${options[@]}"
done
