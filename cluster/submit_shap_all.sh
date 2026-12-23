#!/bin/bash
# SHAP for the all-types scope (Meta model only; used to measure the role of the issue type).
#SBATCH --job-name=jira-shap-all
#SBATCH --partition=dgxh100,dgxa100
#SBATCH --exclude=dgxh100-precis-wn01,dgxa100-ncit-wn01
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
SIF=/export/projects/nlp/containers/vllm.sif
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONPATH=$PWD/.pylibs
cd src
apptainer exec "$SIF" python3 05_shap.py --scope all --feature-sets Meta Meta+Emb
