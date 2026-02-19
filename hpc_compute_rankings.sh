#!/bin/bash
#SBATCH --job-name=rankings
#SBATCH --output=rankings.%j.txt
#SBATCH --time=1:00:00        # this works. actual time is 0:35:00 but we give it some buffer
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

# Compute both IQR and STD rankings in parallel across 60 cores
# (leaving 4 cores free for OS overhead and joblib coordination)
python -u plot_rankings.py compute "${INPUT}" \
    --metric iqr \
    --output-dir "${OUTPUT_DIR}" \
    --n-jobs 60

python -u plot_rankings.py compute "${INPUT}" \
    --metric std \
    --output-dir "${OUTPUT_DIR}" \
    --n-jobs 60
