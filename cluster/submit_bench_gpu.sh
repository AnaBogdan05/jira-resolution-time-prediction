#!/bin/bash
#SBATCH --job-name=jira-gpubench
#SBATCH --partition=dgxh100,dgxa100
#SBATCH --exclude=dgxh100-precis-wn01,dgxa100-ncit-wn01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
SIF=/export/projects/nlp/containers/vllm.sif
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONPATH=$PWD/.pylibs
apptainer exec --nv "$SIF" python3 cluster/bench_gpu.py
