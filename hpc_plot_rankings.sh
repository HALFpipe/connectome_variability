#!/bin/bash
#SBATCH --job-name=plot_rankings
#SBATCH --output=plot_rankings.%j.txt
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

STATS_NC="/scratch-shared/${USER}/results/ds_oasis_stats.nc"
PLOT_DIR="/scratch-shared/${USER}/plots_ranks"

mkdir --parents "${PLOT_DIR}"

python -u plot_rankings.py \
    --stats-nc "${STATS_NC}" \
    --metric iqr \
    --plot-dir "${PLOT_DIR}" \
    --overall-only

python -u plot_rankings.py \
    --stats-nc "${STATS_NC}" \
    --metric std \
    --plot-dir "${PLOT_DIR}" \
    --overall-only
