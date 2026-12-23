#!/bin/bash
# Leakage experiment (04c_leakage.py): creation-time vs stored vs stored+process metadata.
#SBATCH --job-name=jira-leakage
#SBATCH --partition=dgxh100,dgxa100
#SBATCH --exclude=dgxh100-precis-wn01,dgxa100-ncit-wn01
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
SIF=/export/projects/nlp/containers/vllm.sif
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONPATH=$PWD/.pylibs
cd src
apptainer exec "$SIF" python3 04c_leakage.py --scope bug
