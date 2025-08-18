#!/bin/bash

#SBATCH --job-name=1000_permutations
#SBATCH --output=permutation_%A_%a.out # logs/permutation_%A_%a.out
#SBATCH --time=0-0:35:00    #? review 
<<<<<<< HEAD

# Request half a node
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G

=======
#SBATCH --ntasks=1  
#SBATCH --cpus-per-task=60  #? review 
#SBATCH --mem=20G           #? review 
>>>>>>> fe34163 (Add OHBM files and plot_brain.py)
#SBATCH --array=1-5    #1-100  # Runs 100 independent jobs
#SBATCH --partition=genoa

set -e
set -x

INPUT_FILE="/home/${USER}/ds_combined.nc"       # Input original xarray with fm20 and fm24 iterations 
OUTPUT_DIR="/home/${USER}/permutation_results"  # Output wassertein distances based on permuted xarray

start_time=$(date +%s)

micromamba run -n stats python permutation_code/run_permutation.py \
    --job_id ${SLURM_JOB_ID} \
    --task_id ${SLURM_ARRAY_TASK_ID} \
    --input_file $INPUT_FILE \
    --output_dir $OUTPUT_DIR

end_time=$(date +%s)

echo "Completed permutation ${SLURM_ARRAY_TASK_ID} in $((end_time-start_time)) seconds"
