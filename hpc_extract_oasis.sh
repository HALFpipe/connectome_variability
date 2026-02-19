#!/bin/bash

#SBATCH --output=logs_extract/oasis_extract_%j.out
#SBATCH --error=logs_extract/oasis_extract_%j.err

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=3:00:00      # This works for full extraction
#SBATCH --constraint=scratch-node   # <-- Request NVMe access

python -u extract_tar_oasis.py \
    --input-dir repacked-repetitions/ \
    --output /scratch-shared/$USER/ds_oasis.nc \
    --workers 8 \
    --memmap-dir $TMPDIR