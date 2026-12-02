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

SCRATCH="/scratch-shared/${USER}"
cd "${SCRATCH}"

# sbatch plot_rankings.sh       every repetition: results/ into plots_ranks/
# sbatch plot_rankings.sh qc    without the repetitions that failed automated
#                               QC: results_qc/ into plots_ranks_qc/.  Run
#                               compute_stats.sh qc first.  4subs has no
#                               exclusions, so its statistics are the same.
MODE="${1:-full}"
case "${MODE}" in
    full)
        # OASIS_stats.nc is from before compute_stats.sh named the dataset
        # OASIS-3; a fresh full run writes OASIS-3_stats.nc instead.
        OASIS_STATS_NC="${SCRATCH}/results/OASIS_stats.nc"
        STATS_NC="${SCRATCH}/results/CNP_stats.nc"
        PLOT_DIR="${SCRATCH}/plots_ranks"
        EXCLUSIONS=()
        ;;
    qc)
        OASIS_STATS_NC="${SCRATCH}/results_qc/OASIS-3_stats.nc"
        STATS_NC="${SCRATCH}/results_qc/CNP_stats.nc"
        PLOT_DIR="${SCRATCH}/plots_ranks_qc"
        # Panels A to C unpack OASIS-3, so its raw repetitions lose the same.
        EXCLUSIONS=(--exclusions "${SCRATCH}/exclusions-oasis.tsv")
        ;;
    *) echo "Unknown mode '${MODE}': use 'full' or 'qc'" >&2; exit 1 ;;
esac

mkdir --parents "${PLOT_DIR}"

FOURSUBS_STATS_NC="${SCRATCH}/results/4subs_stats.nc"
OASIS_RAW_NC="${SCRATCH}/oasis.nc"

# Fig. 2 : capped at 0.5

python -u plot_rankings.py \
    --stats-nc "${OASIS_STATS_NC}" \
    --metric iqr \
    --plot-dir "${PLOT_DIR}" \
    --raw-nc "${OASIS_RAW_NC}" \
    "${EXCLUSIONS[@]}" \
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
    "${EXCLUSIONS[@]}" \
    --steps-pipeline icaAroma \
    --steps-extreme \
    --xlim 2 \
    --steps-stats-nc "${FOURSUBS_STATS_NC}" "${STATS_NC}" "${OASIS_STATS_NC}" \
    --dataset-name OASIS-3 \
    --order-by OASIS-3
