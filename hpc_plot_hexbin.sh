#!/bin/bash
#SBATCH --job-name=exploratory_oasis
#SBATCH --output=exploratory_oasis.%j.txt
#SBATCH --time=1:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=60
#SBATCH --mem=120G
#SBATCH --partition=genoa

set -e
set -x

eval "$(micromamba shell hook --shell bash)"
micromamba activate stats

cd "/scratch-shared/${USER}"

INPUT="/scratch-shared/${USER}/ds_oasis.nc"
CSV_DIR="/scratch-shared/${USER}/results"
PLOTS_DIR="/scratch-shared/${USER}/plots_exploratory"

mkdir --parents "${PLOTS_DIR}"

# Step 1: compute IQR rankings (produces pipeline_data CSV with cell_idx and mean_r)
# ! Skip if already done.
IQR_CSV="${CSV_DIR}/ds_oasis_iqr_pipeline_data.csv"
if [ ! -f "${IQR_CSV}" ]; then
    python -u plot_rankings.py compute "${INPUT}" \
        --metric iqr \
        --output-dir "${CSV_DIR}" \
        --dataset-name ds_oasis \
        --n-jobs 60
fi

# Step 2: generate hexbin plots from the pre-computed CSV
python -u plot_r_exploratory.py \
    --precomputed-csv "${IQR_CSV}" \
    --all-pipelines \
    --output-dir "${PLOTS_DIR}"
