#!/bin/bash
#SBATCH --job-name=stats_oasis
#SBATCH --output=stats_oasis.%j.txt
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --partition=genoa

set -e
set -x

eval "$(micromamba shell hook --shell bash)"
micromamba activate stats

cd "/scratch-shared/${USER}"
INPUT="/scratch-shared/${USER}/ds_oasis.nc"
OUTPUT_DIR="/scratch-shared/${USER}/results"

mkdir --parents "${OUTPUT_DIR}"

python -u compute_stats_xarray.py "${INPUT}" \
    --output-dir "${OUTPUT_DIR}" \
    --dataset-name ds_oasis \
    --use-dask \
    --n-workers 16
