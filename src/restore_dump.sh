#!/usr/bin/env bash
# Extract the mongodump archive from the Zenodo zip and restore it into the local MongoDB container.
# Command follows "3. DataDump/README.md" of the dataset. Restored size is ~60 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=data/raw
ARCHIVE=$RAW/mongodump-JiraReposAnon.archive
if [ ! -f "$ARCHIVE" ]; then
  unzip -o -j "$RAW/ThePublicJiraDataset.zip" "ThePublicJiraDataset/3. DataDump/mongodump-JiraReposAnon.archive" -d "$RAW"
fi
mkdir -p "$RAW/datadef"
unzip -o -j -q "$RAW/ThePublicJiraDataset.zip" "ThePublicJiraDataset/0. DataDefinition/*.json" -d "$RAW/datadef"
docker exec jira-mongo mongorestore --gzip --archive=/dump/mongodump-JiraReposAnon.archive \
  --nsFrom "JiraReposAnon.*" --nsTo "JiraReposAnon.*" --numInsertionWorkersPerCollection=2 \
  2>&1 | tee results/logs/restore.log
