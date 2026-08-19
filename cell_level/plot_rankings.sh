#!/bin/bash
#SBATCH --job-name=plot_rankings
#SBATCH --output=plot_rankings.%j.txt
#SBATCH --time=1:00:00 #verified ?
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

# STATS_NC="/scratch-shared/${USER}/results/ds_oasis_stats.nc"
STATS_NC="/scratch-shared/${USER}/results/ds_000030_stats.nc"
RAW_NC="/scratch-shared/${USER}/ds000030.nc"
PLOT_DIR="/scratch-shared/${USER}/plots_ranks"

mkdir --parents "${PLOT_DIR}"

python -u plot_rankings.py \
    --stats-nc "${STATS_NC}" \
    --metric iqr \
    --plot-dir "${PLOT_DIR}" \
    --overall-only \
    --raw-nc "${RAW_NC}" \
    --cell-regions "RH_DefaultA_pCunPCC_1" "RH_DefaultA_PFCm_4"

# The grand explainer: columns A and B from the four-subject dataset, which is
# the one whose raw repetitions are small enough to draw, and the ranking column
# drawn for all three datasets at once, ranked by oasis.
#
# Column C needs nothing but the stats files. A and B need the raw file of the
# dataset they unpack, and its region names: that dataset carries the 400-ROI
# 7-network atlas ("RH_Default_pCunPCC_1"), not the 434-ROI 17-network one the
# other two use ("RH_DefaultA_pCunPCC_1"), so the fragments below differ from
# those above.
#
# --example-dataset has to be spelled out: it otherwise defaults to the name of
# the --raw-nc file, which is ds_fm25_2 here, while the statistics of that same
# dataset are called ds_4subs.  The names that matter are the ones given to
# compute_stats_xarray.py in hpc_compute_stats.sh; keep the two scripts in step.
FOURSUBS_STATS_NC="/scratch-shared/${USER}/results/ds_4subs_stats.nc"
FOURSUBS_RAW_NC="/scratch-shared/${USER}/ds_fm25_2.nc"
OASIS_STATS_NC="/scratch-shared/${USER}/results/ds_oasis_stats.nc"

python -u plot_rankings.py \
    --stats-nc "${FOURSUBS_STATS_NC}" \
    --metric iqr \
    --plot-dir "${PLOT_DIR}" \
    --overall-only \
    --raw-nc "${FOURSUBS_RAW_NC}" \
    --cell-regions "RH_Default_pCunPCC_1" "RH_Default_PFCdPFCm_4" \
    --grand-stats-nc "${FOURSUBS_STATS_NC}" "${OASIS_STATS_NC}" "${STATS_NC}" \
    --example-dataset ds_4subs \
    --order-by ds_oasis
