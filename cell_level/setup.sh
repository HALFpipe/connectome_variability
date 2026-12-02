#!/bin/bash
# Pull all the necessary analysis files from the repo and copy data.

set -e
set -x

SCRATCH="/scratch-shared/${USER}"
PROJECT="/gpfs/work5/0/prjs1434/case-control-comparison"
REPO_URL="https://github.com/HALFpipe/connectome_variability.git"
REPO_DIR="${SCRATCH}/connectome_variability"
BRANCH="${BRANCH:-main}"

mkdir --parents "${SCRATCH}"


INPUTS=(
    "${PROJECT}/ds000030.nc"
    "${PROJECT}/oasis.nc"
    "${HOME}/IMPORTANT/ds_fm25_2.nc"
)

for input in "${INPUTS[@]}"; do
    cp --update --verbose "${input}" "${SCRATCH}/"
done

if [[ -d "${REPO_DIR}/.git" ]]; then
    git -C "${REPO_DIR}" fetch origin "${BRANCH}"
    git -C "${REPO_DIR}" reset --hard "origin/${BRANCH}"
else
    git clone --branch "${BRANCH}" "${REPO_URL}" "${REPO_DIR}"
fi


SCRIPTS=(
    compute_stats_xarray.py
    utils.py
    plot_hexbin.py
    plot_icc.py
    plot_rankings.py
    compute_stats.sh
    plot_hexbin.sh
    plot_icc.sh
    plot_rankings.sh
    CNP_subjects.txt
    exclusions-ds000030.tsv
    exclusions-oasis.tsv
)

for script in "${SCRIPTS[@]}"; do
    cp --verbose "${REPO_DIR}/cell_level/${script}" "${SCRATCH}/"
done
