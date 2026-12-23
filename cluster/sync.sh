#!/bin/bash
# Run from the project root in WSL. Nothing is deleted on either side; newer files win.
#   cluster/sync.sh push-emb    # embedding job inputs (code + texts)
#   cluster/sync.sh push-train  # training job inputs (code + processed features/texts/embeddings)
#   cluster/sync.sh push-leakage  # inputs of the leakage experiment (interim parquet files)
#   cluster/sync.sh pull        # embeddings, results (tables, predictions, logs) and slurm logs -> local
set -euo pipefail
# Your login is read from cluster/sync.local (not versioned), e.g.:  HOST=<user>@fep.grid.pub.ro
[ -f "$(dirname "$0")/sync.local" ] && source "$(dirname "$0")/sync.local"
HOST=${HOST:?set HOST=<user>@fep.grid.pub.ro, in the environment or in cluster/sync.local}
REMOTE=${REMOTE:-jira-resolution-time}
case "${1:-}" in
  push|push-emb)
    rsync -av --update --relative src/03b_embed_text.py cluster/ "$HOST:$REMOTE/"
    rsync -av --update data/processed/texts.parquet "$HOST:$REMOTE/data/processed/" ;;
  push-train)
    rsync -av --update --relative src/*.py cluster/ "$HOST:$REMOTE/"
    rsync -av --update data/processed/features_bug.parquet data/processed/features_all.parquet \
      data/processed/texts.parquet data/processed/emb_minilm.parquet "$HOST:$REMOTE/data/processed/" ;;
  push-leakage)
    rsync -av --update --relative src/*.py cluster/ "$HOST:$REMOTE/"
    rsync -av --update data/interim/*.parquet "$HOST:$REMOTE/data/interim/"
    ssh "$HOST" "mkdir -p $REMOTE/data/raw/datadef $REMOTE/results/tables"
    rsync -av --update data/raw/datadef/jira_issuetype_thematic_analysis.json "$HOST:$REMOTE/data/raw/datadef/"
    rsync -av --update results/tables/apache_sample_projects.csv "$HOST:$REMOTE/results/tables/" ;;
  pull)
    rsync -av --update "$HOST:$REMOTE/data/processed/emb_*.parquet" data/processed/ || true
    rsync -av --update "$HOST:$REMOTE/results/" results/ || true
    rsync -av --update "$HOST:$REMOTE/slurm-*.out" results/logs/ || true ;;
  *) echo "usage: $0 push-emb|push-train|pull"; exit 1 ;;
esac
