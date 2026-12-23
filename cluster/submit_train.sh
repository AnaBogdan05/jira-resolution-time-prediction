#!/bin/bash
# CPU-only job array for 04_train_eval.py on the DGX partitions (no GPU requested; limits from the cluster guide).
# One task = one (protocol, scope, instance). Submit from ~/jira-resolution-time:
#   sbatch cluster/submit_train.sh                        # all 28 tasks
#   sbatch --array=0 cluster/submit_train.sh --quick      # smoke test of the first task
#SBATCH --job-name=jira-train
#SBATCH --partition=dgxh100,dgxa100
#SBATCH --exclude=dgxh100-precis-wn01,dgxa100-ncit-wn01
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-27%6
#SBATCH --output=slurm-%A_%a.out
set -euo pipefail
SIF=/export/projects/nlp/containers/vllm.sif
INSTANCES=(Qt MongoDB Sakai Spring MariaDB JiraEcosystem Apache)
PROTOCOLS=(within cross)
SCOPES=(bug all)
i=${SLURM_ARRAY_TASK_ID}
inst=${INSTANCES[$((i % 7))]}
scope=${SCOPES[$(((i / 7) % 2))]}
protocol=${PROTOCOLS[$((i / 14))]}
echo "task $i: protocol=$protocol scope=$scope instance=$inst"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONPATH=$PWD/.pylibs
cd src
apptainer exec "$SIF" python3 04_train_eval.py --protocol "$protocol" --scope "$scope" \
  --instances "$inst" --trials 30 --suffix "_$inst" "$@"
