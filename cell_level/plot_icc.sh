#!/bin/bash
#SBATCH --job-name=icc_plot
#SBATCH --output=icc_plot.%j.txt
#SBATCH --time=0:05:00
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

# STATS_NC="/scratch-shared/${USER}/results/ds_oasis_stats.nc"
STATS_NC="/scratch-shared/${USER}/results/ds_000030_stats.nc"
PLOTS_DIR="/scratch-shared/${USER}/plots_icc"

mkdir --parents "${PLOTS_DIR}"

python -u plot_icc.py \
    --stats-nc "${STATS_NC}" \
    --all-pipelines \
    --output-dir "${PLOTS_DIR}"
