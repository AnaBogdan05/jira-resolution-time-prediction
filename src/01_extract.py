"""MongoDB -> Parquet, one file per instance, with field values reconstructed at creation time.

For every issue of the selected instances (all issues, not only eligible ones, because
backlog features need the full project history) we export:
  - final values (suffix _final) that are needed for the target or for diagnostics only;
  - values at creation (suffix _c) reconstructed from changelog.histories:
      single-valued fields (priority, issuetype, summary, description, environment, assignee):
          value at creation = 'from' side of the earliest change of that field, else final value;
      multi-valued fields (Component, Version = affects versions):
          start from the final set and undo every change, newest first;
      labels: the 'fromString' of the earliest change holds the full space-separated list.
  - diagnostics: number of reopenings, whether the issue moved project.
Comments and attachments are never exported (post-creation information; attachments are
not present in the anonymised dump).

Apache is restricted to a random sample of whole projects (D8), saved to
results/tables/apache_sample_projects.csv.

Outputs: data/interim/<instance>.parquet, results/logs/extract_counts.csv
"""
import json
import random
from datetime import datetime

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pymongo import MongoClient

import config as C

SINGLE = {"priority": "priority", "issuetype": "issuetype", "summary": "summary",
          "description": "description", "environment": "environment"}
MULTI = {"Component": "components", "Version": "versions"}
KEEP_FIELDS = list(SINGLE) + list(MULTI) + ["labels", "assignee", "status", "project"]

PROJECTION = {
    "_id": 0, "id": 1, "key": 1,
    "created": "$fields.created", "resolutiondate": "$fields.resolutiondate",
    "resolution": "$fields.resolution.name", "status": "$fields.status.name",
    "issuetype": "$fields.issuetype.name", "priority": "$fields.priority.name",
    "project": "$fields.project.key", "summary": "$fields.summary",
    "description": "$fields.description", "environment": "$fields.environment",
    "components": "$fields.components.name", "versions": "$fields.versions.name",
    "labels": "$fields.labels",
    # Jira Server stores user ids in `key`, Jira Cloud (e.g. Sakai, JiraEcosystem) in `accountId`
    "reporter": {"$ifNull": ["$fields.reporter.key", "$fields.reporter.accountId"]},
    "assignee": {"$ifNull": ["$fields.assignee.key", "$fields.assignee.accountId"]},
    # keep only changelog items for the fields we reconstruct
    "histories": {"$map": {
        "input": {"$ifNull": ["$changelog.histories", []]}, "as": "h",
        "in": {"created": "$$h.created", "items": {"$filter": {
            "input": {"$ifNull": ["$$h.items", []]}, "as": "i",
            "cond": {"$in": ["$$i.field", KEEP_FIELDS]}}}}}},
}


def parse_ts(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%f%z") if s else None


def bug_types():
    th = json.loads(C.THEMATIC_FILE.read_text())
    return {inst: {t for t, v in m.items() if v.get("code") == C.BUG_CODE} for inst, m in th.items()}


def sample_apache_projects(db, bugs):
    """Random whole-project sample of Apache, seed 42, until the target number of eligible bugs."""
    pipeline = [
        {"$match": {"fields.resolutiondate": {"$ne": None},
                    "fields.issuetype.name": {"$in": sorted(bugs)}}},
        {"$project": {"p": "$fields.project.key", "r": {"$toLower": "$fields.resolution.name"}}},
        {"$match": {"r": {"$in": sorted(C.FIXED_LIKE)}}},
        {"$group": {"_id": "$p", "n": {"$sum": 1}}},
    ]
    counts = {d["_id"]: d["n"] for d in db["Apache"].aggregate(pipeline, allowDiskUse=True)}
    projects = sorted(counts)
    random.Random(C.SEED).shuffle(projects)
    chosen, total = [], 0
    for p in projects:
        if total >= C.APACHE_TARGET_ELIGIBLE_BUGS:
            break
        chosen.append(p)
        total += counts[p]
    out = pd.DataFrame({"project": chosen, "eligible_bugs_approx": [counts[p] for p in chosen]})
    out.to_csv(C.TABLES / "apache_sample_projects.csv", index=False)
    print(f"Apache sample: {len(chosen)} of {len(projects)} projects, ~{total:,} eligible bugs")
    return chosen


def reconstruct(doc):
    hist = sorted(((parse_ts(h["created"]), h["items"]) for h in doc.get("histories") or [] if h.get("items")),
                  key=lambda x: x[0])
    first = {}  # field -> earliest item
    for _, items in hist:
        for it in items:
            first.setdefault(it["field"], it)

    row = {}
    for f, col in SINGLE.items():
        row[f"{col}_c"] = first[f].get("fromString") if f in first else doc.get(col)
        row[f"{col}_changed"] = f in first
    row["assignee_c"] = first["assignee"].get("from") if "assignee" in first else doc.get("assignee")

    for f, col in MULTI.items():
        s = set(doc.get(col) or [])
        for _, items in reversed(hist):
            for it in reversed(items):
                if it["field"] == f:
                    if it.get("toString"):
                        s.discard(it["toString"])
                    if it.get("fromString"):
                        s.add(it["fromString"])
        row[f"{col}_c"] = "|".join(sorted(s))
        row[f"{col}_changed"] = f in first

    if "labels" in first:
        row["labels_c"] = "|".join(sorted((first["labels"].get("fromString") or "").split()))
    else:
        row["labels_c"] = "|".join(sorted(doc.get("labels") or []))
    row["labels_changed"] = "labels" in first

    row["n_reopened"] = sum(1 for _, items in hist for it in items
                            if it["field"] == "status" and (it.get("toString") or "").lower() == "reopened")
    row["moved_project"] = "project" in first
    return row


def export_instance(db, inst, bugs, projects=None):
    out_path = C.DATA_INTERIM / f"{inst}.parquet"
    match = {"fields.project.key": {"$in": projects}} if projects else {}
    cursor = db[inst].aggregate([{"$match": match}, {"$project": PROJECTION}],
                                allowDiskUse=True, batchSize=1000)
    writer, buf, n = None, [], 0

    def flush():
        nonlocal writer, buf
        if not buf:
            return
        table = pa.Table.from_pandas(pd.DataFrame(buf), preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema)
        writer.write_table(table.cast(writer.schema))
        buf = []

    for doc in cursor:
        r = {
            "instance": inst, "issue_id": f"{inst}-{doc['id']}", "key": doc.get("key"),
            "project": doc.get("project"), "created": doc.get("created"),
            "resolutiondate": doc.get("resolutiondate"), "resolution": doc.get("resolution"),
            "status_final": doc.get("status"), "issuetype_final": doc.get("issuetype"),
            "priority_final": doc.get("priority"), "reporter": doc.get("reporter"),
            "n_components_final": len(doc.get("components") or []),
        }
        r.update(reconstruct(doc))
        r["is_bug_c"] = r["issuetype_c"] in bugs
        r["is_bug_final"] = r["issuetype_final"] in bugs
        for k in ("summary_c", "description_c", "environment_c"):
            r[k] = None if r[k] is None else str(r[k])
        buf.append(r)
        n += 1
        if len(buf) >= 20_000:
            flush()
            print(f"  {inst}: {n:,}", flush=True)
    flush()
    if writer:
        writer.close()
    return n


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="*", default=C.INSTANCES)
    args = ap.parse_args()
    for d in (C.DATA_INTERIM, C.TABLES, C.LOGS):
        d.mkdir(parents=True, exist_ok=True)
    db = MongoClient(C.MONGO_URI)[C.MONGO_DB]
    bugs = bug_types()
    counts = []
    for inst in args.instances:
        projects = sample_apache_projects(db, bugs[inst]) if inst == "Apache" else None
        n = export_instance(db, inst, bugs[inst], projects)
        counts.append({"instance": inst, "n_exported": n})
        print(f"{inst}: exported {n:,} issues", flush=True)
    log = C.LOGS / "extract_counts.csv"
    old = pd.read_csv(log) if log.exists() else pd.DataFrame(columns=["instance", "n_exported"])
    new = pd.DataFrame(counts)
    pd.concat([old[~old["instance"].isin(new["instance"])], new]).to_csv(log, index=False)


if __name__ == "__main__":
    main()
