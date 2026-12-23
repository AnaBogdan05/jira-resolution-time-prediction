#!/bin/bash
# Ablation (T5) + SHAP (RQ4) on CPU; needs best_params_within_<scope>_<instance>.json from 04_train_eval.py.
#   sbatch --dependency=afterok:<within-bug task ids> cluster/submit_shap_ablation.sh [bug|all]
#SBATCH --job-name=jira-shap-abl
#SBATCH --partition=dgxh100,dgxa100
#SBATCH --exclude=dgxh100-precis-wn01,dgxa100-ncit-wn01
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
SCOPE=${1:-bug}
SIF=/export/projects/nlp/containers/vllm.sif
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONPATH=$PWD/.pylibs
cd src
apptainer exec "$SIF" python3 04b_ablation.py --scope "$SCOPE"
apptainer exec "$SIF" python3 05_shap.py --scope "$SCOPE"
