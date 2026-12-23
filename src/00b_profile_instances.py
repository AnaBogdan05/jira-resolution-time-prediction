"""Profile all 16 Jira instances to support the instance selection (docs/data_selection.md).

Reads only light, projected fields from MongoDB (no changelogs/comments).
Bug classification uses the dataset authors' thematic mapping
(data/raw/datadef/jira_issuetype_thematic_analysis.json, code == "Bug Report").

Outputs:
  results/tables/instance_profile.csv
  results/tables/resolution_values.csv   (resolution name counts per instance)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pymongo import MongoClient

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIXED_LIKE = {"fixed", "done", "resolved", "complete", "completed", "implemented"}

PIPELINE = [
    {"$project": {
        "_id": 0,
        "created": "$fields.created",
        "resolutiondate": "$fields.resolutiondate",
        "resolution": "$fields.resolution.name",
        "issuetype": "$fields.issuetype.name",
        "priority": "$fields.priority.name",
        "project": "$fields.project.key",
        "desc_len": {"$strLenCP": {"$ifNull": [{"$toString": "$fields.description"}, ""]}},
        "n_components": {"$size": {"$ifNull": ["$fields.components", []]}},
        "n_labels": {"$size": {"$ifNull": ["$fields.labels", []]}},
    }}
]


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    thematic = json.loads((ROOT / "data/raw/datadef/jira_issuetype_thematic_analysis.json").read_text())
    db = MongoClient("mongodb://localhost:27017")["JiraReposAnon"]

    rows, res_rows = [], []
    for inst in sorted(db.list_collection_names()):
        df = pd.DataFrame(list(db[inst].aggregate(PIPELINE, allowDiskUse=True)))
        created = pd.to_datetime(df["created"], utc=True, errors="coerce")
        resolved = pd.to_datetime(df["resolutiondate"], utc=True, errors="coerce")
        hours = (resolved - created).dt.total_seconds() / 3600

        bug_types = {t for t, v in thematic.get(inst, {}).items() if v.get("code") == "Bug Report"}
        is_bug = df["issuetype"].isin(bug_types)
        fixed = df["resolution"].fillna("").str.lower().isin(FIXED_LIKE)
        eligible = resolved.notna() & fixed & (hours > 0)

        for name, cnt in df["resolution"].fillna("<none>").value_counts().items():
            res_rows.append({"instance": inst, "resolution": name, "count": int(cnt)})

        rows.append({
            "instance": inst,
            "n_issues": len(df),
            "n_projects": df["project"].nunique(),
            "first_created": created.min().date(),
            "last_created": created.max().date(),
            "pct_resolutiondate": 100 * resolved.notna().mean(),
            "pct_fixed_like": 100 * fixed.mean(),
            "pct_bug": 100 * is_bug.mean(),
            "bug_types": "|".join(sorted(bug_types)),
            "pct_priority": 100 * df["priority"].notna().mean(),
            "pct_description": 100 * (df["desc_len"] > 0).mean(),
            "pct_components": 100 * (df["n_components"] > 0).mean(),
            "pct_labels": 100 * (df["n_labels"] > 0).mean(),
            "n_priority_levels": df["priority"].nunique(),
            "n_eligible_all": int(eligible.sum()),
            "n_eligible_bug": int((eligible & is_bug).sum()),
            "median_hours_eligible_bug": float(np.nanmedian(hours[eligible & is_bug])) if (eligible & is_bug).any() else np.nan,
        })
        print(f"{inst:15s} n={len(df):>9,}  eligible_bug={rows[-1]['n_eligible_bug']:>8,}", flush=True)

    prof = pd.DataFrame(rows).sort_values("n_issues", ascending=False)
    prof.round(1).to_csv(TABLES / "instance_profile.csv", index=False)
    pd.DataFrame(res_rows).to_csv(TABLES / "resolution_values.csv", index=False)
    print(f"Wrote {TABLES / 'instance_profile.csv'}")


if __name__ == "__main__":
    main()
