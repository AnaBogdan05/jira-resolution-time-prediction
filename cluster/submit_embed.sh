#!/bin/bash
# Slurm job: sentence embeddings on one GPU. Submit from ~/jira-resolution-time on fep.grid.pub.ro:
#   sbatch cluster/submit_embed.sh --limit 1000 --output /tmp/smoke_emb.parquet   # smoke test
#   sbatch cluster/submit_embed.sh                                              # full run
#SBATCH --job-name=jira-emb
#SBATCH --partition=dgxh100,dgxa100
#SBATCH --exclude=dgxh100-precis-wn01,dgxa100-ncit-wn01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
SIF=/export/projects/nlp/containers/vllm.sif
export HF_HOME=/export/projects/nlp/.cache
IN=data/processed/texts.parquet
OUT=data/processed/emb_minilm.parquet
# allow --output override for smoke tests
for a in "$@"; do [[ "$a" == "--output" ]] && OUT=""; done
apptainer exec --nv -B /export/projects/nlp "$SIF" \
  python3 src/03b_embed_text.py --input "$IN" ${OUT:+--output "$OUT"} "$@"
