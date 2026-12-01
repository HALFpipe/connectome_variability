#!/bin/bash
#SBATCH --job-name=plot_rankings
#SBATCH --output=plot_rankings.%j.txt
#SBATCH --time=0:10:00 #verified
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

# STATS_NC="/scratch-shared/${USER}/results/OASIS_stats.nc"
STATS_NC="/scratch-shared/${USER}/results/CNP_stats.nc"
PLOT_DIR="/scratch-shared/${USER}/plots_ranks"

mkdir --parents "${PLOT_DIR}"

# Fig. 2 : capped at 0.5    
FOURSUBS_STATS_NC="/scratch-shared/${USER}/results/4subs_stats.nc"
OASIS_STATS_NC="/scratch-shared/${USER}/results/OASIS_stats.nc"
OASIS_RAW_NC="/scratch-shared/${USER}/oasis.nc"

python -u plot_rankings.py \
    --stats-nc "${OASIS_STATS_NC}" \
    --metric iqr \
    --plot-dir "${PLOT_DIR}" \
    --raw-nc "${OASIS_RAW_NC}" \
    --steps-pipeline icaAroma \
    --steps-target 0.1 \
    --steps-stats-nc "${FOURSUBS_STATS_NC}" "${STATS_NC}" "${OASIS_STATS_NC}" \
    --dataset-name OASIS-3 \
    --order-by OASIS-3


# Fig. 2 : axis capped at 2, the largest an IQR of r can be, so the
# tails are shown whole. 
python -u plot_rankings.py \
    --stats-nc "${OASIS_STATS_NC}" \
    --metric iqr \
    --plot-dir "${PLOT_DIR}" \
    --raw-nc "${OASIS_RAW_NC}" \
    --steps-pipeline icaAroma \
    --steps-extreme \
    --xlim 2 \
    --steps-stats-nc "${FOURSUBS_STATS_NC}" "${STATS_NC}" "${OASIS_STATS_NC}" \
    --dataset-name OASIS-3 \
    --order-by OASIS-3
