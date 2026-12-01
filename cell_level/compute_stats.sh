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
OUTPUT_DIR="${SCRATCH}/results"

cd "${SCRATCH}"
mkdir --parents "${OUTPUT_DIR}"

# "<input file>:<dataset name>[:<subject file>]".  The dataset name prefixes the
# output <name>_stats.nc.  The subject file, when given, is a text list of the
# subject IDs to keep -- ds000030 is restricted to the 38 SCZ and 91 HC subjects
# that enter the analysis, and that list lives in its own file rather than here.

DATASETS=(
    "ds_fm25_2.nc:4subs"
    "oasis.nc:OASIS-3"
    "ds000030.nc:CNP:CNP_subjects.txt"
)

for entry in "${DATASETS[@]}"; do
    IFS=":" read -r file name subjects <<< "${entry}"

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

    python -u compute_stats_xarray.py "${options[@]}"
done
