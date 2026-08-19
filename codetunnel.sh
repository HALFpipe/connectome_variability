#!/bin/bash

#SBATCH --job-name=code-tunnel
#SBATCH --output=code-tunnel.%j.txt
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=2:05:00

##SBATCH --mem-per-cpu=3840

# Tell the controller to send SIGTERM to the job 60 secs
# before its time ends to give it a chance for cleanup
#    SBATCH --signal=B:TERM@60

set -x
code tunnel --verbose --name snellius