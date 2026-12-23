"""Stored (final) field values and post-creation activity, for the leakage experiment (04c).

These values are NEVER used by the main pipeline. They reproduce what a study would use if it
took the dump's stored values at face value ("stored") or added process information that only
exists after creation ("process"), as several prior studies do.

Per issue of the selected instances (Apache: the same project sample as 01_extract.py):
  stored : n_labels_final, n_versions_final, n_fixversions_final, has_assignee_final,
           has_environment_final, len_summary_final, len_description_final, n_words_description_final
  process: n_comments, n_comment_authors, n_histories, n_status_changes, n_participants,
           hours_to_first_change (first change-history entry after creation)
Counts cover the whole stored history of the issue, i.e. also after resolution, which is exactly
what a model trained on the raw dump would see.

Output: data/interim/<instance>_post.parquet
"""
from datetime import datetime

import pandas as pd
from pymongo import MongoClient

import config as C

ID = lambda path: {"$ifNull": [f"{path}.key", f"{path}.accountId"]}  # noqa: E731  (Server vs Cloud ids)

PROJECTION = {
    "_id": 0, "id": 1, "created": "$fields.created",
    "n_labels_final": {"$size": {"$ifNull": ["$fields.labels", []]}},
    "n_versions_final": {"$size": {"$ifNull": ["$fields.versions", []]}},
    "n_fixversions_final": {"$size": {"$ifNull": ["$fields.fixVersions", []]}},
    "has_assignee_final": {"$cond": [{"$ifNull": [ID("$fields.assignee"), False]}, 1, 0]},
    "env": {"$ifNull": [{"$toString": "$fields.environment"}, ""]},
    "len_summary_final": {"$strLenCP": {"$ifNull": [{"$toString": "$fields.summary"}, ""]}},
    "desc": {"$ifNull": [{"$toString": "$fields.description"}, ""]},
    "n_comments": {"$size": {"$ifNull": ["$fields.comments", []]}},
    "comment_authors": {"$map": {"input": {"$ifNull": ["$fields.comments", []]}, "as": "c", "in": ID("$$c.author")}},
    "history_authors": {"$map": {"input": {"$ifNull": ["$changelog.histories", []]}, "as": "h", "in": ID("$$h.author")}},
    "history_times": {"$map": {"input": {"$ifNull": ["$changelog.histories", []]}, "as": "h", "in": "$$h.created"}},
    "n_status_changes": {"$sum": {"$map": {
        "input": {"$ifNull": ["$changelog.histories", []]}, "as": "h",
        "in": {"$size": {"$filter": {"input": {"$ifNull": ["$$h.items", []]}, "as": "i",
                                      "cond": {"$eq": ["$$i.field", "status"]}}}}}}},
    "reporter": ID("$fields.reporter"),
}


def parse(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%f%z")


def main():
    db = MongoClient(C.MONGO_URI)[C.MONGO_DB]
    apache_projects = pd.read_csv(C.TABLES / "apache_sample_projects.csv")["project"].tolist()
    for inst in C.INSTANCES:
        match = {"fields.project.key": {"$in": apache_projects}} if inst == "Apache" else {}
        rows = []
        for d in db[inst].aggregate([{"$match": match}, {"$project": PROJECTION}], allowDiskUse=True, batchSize=2000):
            created = parse(d["created"])
            times = sorted(parse(t) for t in d.get("history_times") or [] if t)
            participants = {a for a in (d.get("comment_authors") or []) + (d.get("history_authors") or []) if a}
            desc = d.get("desc") or ""
            rows.append({
                "issue_id": f"{inst}-{d['id']}",
                "n_labels_final": d["n_labels_final"], "n_versions_final": d["n_versions_final"],
                "n_fixversions_final": d["n_fixversions_final"], "has_assignee_final": d["has_assignee_final"],
                "has_environment_final": int(bool((d.get("env") or "").strip())),
                "len_summary_final": d["len_summary_final"], "len_description_final": len(desc),
                "n_words_description_final": len(desc.split()),
                "n_comments": d["n_comments"],
                "n_comment_authors": len({a for a in d.get("comment_authors") or [] if a}),
                "n_histories": len(times), "n_status_changes": d["n_status_changes"],
                "n_participants": len(participants | ({d["reporter"]} if d.get("reporter") else set())),
                "hours_to_first_change": (times[0] - created).total_seconds() / 3600 if times else None,
            })
        pd.DataFrame(rows).to_parquet(C.DATA_INTERIM / f"{inst}_post.parquet", index=False)
        print(f"{inst}: {len(rows):,} issues", flush=True)


if __name__ == "__main__":
    main()
