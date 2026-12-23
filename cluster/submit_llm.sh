#!/bin/bash
# LLM baseline (04f_llm.py) with vLLM on one GPU. Submit from ~/jira-resolution-time:
#   sbatch cluster/submit_llm.sh --quick 50      # smoke test
#   sbatch cluster/submit_llm.sh                 # full run, Qwen3-30B-A3B
#   sbatch cluster/submit_llm.sh --model meta-llama/Meta-Llama-3.1-8B-Instruct --label Llama-3.1-8B --suffix _llm_llama
#SBATCH --job-name=jira-llm
#SBATCH --partition=dgxh100,dgxa100
#SBATCH --exclude=dgxh100-precis-wn01,dgxa100-ncit-wn01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
SIF=/export/projects/nlp/containers/vllm.sif
export HF_HOME=/export/projects/nlp/.cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONPATH=$PWD/.pylibs
cd src
apptainer exec --nv -B /export/projects/nlp "$SIF" python3 04f_llm.py "$@"
