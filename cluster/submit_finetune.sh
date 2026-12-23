#!/bin/bash
# Fine-tuned transformer baseline (04d_finetune.py) on one GPU.
#SBATCH --job-name=jira-finetune
#SBATCH --partition=dgxh100,dgxa100
#SBATCH --exclude=dgxh100-precis-wn01,dgxa100-ncit-wn01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
SIF=/export/projects/nlp/containers/vllm.sif
export HF_HOME=/export/projects/nlp/.cache OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONPATH=$PWD/.pylibs
cd src
apptainer exec --nv -B /export/projects/nlp "$SIF" python3 04d_finetune.py --scope bug --model roberta-base "$@"
