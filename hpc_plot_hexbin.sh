#!/bin/bash
#SBATCH --job-name=hexbin_oasis
#SBATCH --output=hexbin_oasis.%j.txt
#SBATCH --time=0:15:00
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

STATS_NC="/scratch-shared/${USER}/results/ds_oasis_stats.nc"
PLOTS_DIR="/scratch-shared/${USER}/plots_exploratory"

mkdir --parents "${PLOTS_DIR}"

# python -u plot_hexbin.py \
#     --stats-nc "${STATS_NC}" \
#     --all-pipelines \
#     --all-cells \
#     --save-all-plots \
#     --output-dir "${PLOTS_DIR}"

python -u plot_hexbin.py \
    --stats-nc "${STATS_NC}" \
    --all-pipelines \
    --all-cells \
    --median \
    --save-all-plots \
    --output-dir "${PLOTS_DIR}"
