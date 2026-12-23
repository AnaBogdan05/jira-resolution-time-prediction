"""Inclusion criteria, target, censoring control and temporal splits.

Two scopes are built independently: "bug" (main) and "all" (secondary).
Steps per instance and scope (every step is counted in results/tables/flow_table.csv):
  1. exported issues
  2. in scope (issue type AT CREATION: bug, or bug/task/improvement/story/feature)
  3. resolutiondate present
  4. fixed-like resolution (D6)
  5. duration > 0
  6. de-duplicated by issue_id
  7. right-censoring control (D9): drop issues created after snapshot - W, where W = 365 days and
     snapshot is the latest `created` timestamp of the instance export
  8. observation window: keep issues resolved within W of creation (replaces the brief's
     99th-percentile filter; the train p99 is still reported in the flow table)
  9. temporal split 70/10/20 by `created` (train/val/test)

Target: resolution_hours = resolutiondate - created. Class thresholds are computed later on
the train split only (03_features.py / 04_train_eval.py).

Outputs: data/processed/issues_<scope>.parquet, results/tables/flow_table.csv
"""
import json

import numpy as np
import pandas as pd

import config as C

ALL_TYPES_CODES = {"Bug Report", "Task", "Improvement Suggestion", "Story", "New Feature", "Feature Request"}
ALL_TYPES_NAMES = {"Improvement", "Story"}  # D10: e.g. MariaDB maps "Improvement" to "Unclear"
SPLIT = (0.7, 0.1, 0.2)
WINDOW_HOURS = 365 * 24  # D9


def type_codes():
    th = json.loads(C.THEMATIC_FILE.read_text())
    return {inst: {t: v.get("code") for t, v in m.items()} for inst, m in th.items()}


def temporal_split(created: pd.Series) -> pd.Series:
    order = created.rank(method="first").astype(int) - 1
    n = len(created)
    n_tr, n_va = int(SPLIT[0] * n), int((SPLIT[0] + SPLIT[1]) * n)
    return pd.Series(np.where(order < n_tr, "train", np.where(order < n_va, "val", "test")), index=created.index)


def clean_instance(df, inst, scope, codes):
    flow = {"instance": inst, "scope": scope, "1_exported": len(df)}
    code = df["issuetype_c"].map(codes.get(inst, {}))
    if scope == "bug":
        d = df[code == C.BUG_CODE]
    else:
        d = df[code.isin(ALL_TYPES_CODES) | df["issuetype_c"].isin(ALL_TYPES_NAMES)]
    flow["2_in_scope"] = len(d)

    d = d[d["resolutiondate"].notna()]
    flow["3_resolved"] = len(d)
    d = d[d["resolution"].fillna("").str.lower().isin(C.FIXED_LIKE)]
    flow["4_fixed_like"] = len(d)

    d = d.assign(resolution_hours=(d["resolutiondate_ts"] - d["created_ts"]).dt.total_seconds() / 3600)
    d = d[d["resolution_hours"] > 0]
    flow["5_positive_duration"] = len(d)
    d = d.drop_duplicates("issue_id")
    flow["6_dedup"] = len(d)

    prelim = temporal_split(d["created_ts"])
    p99 = float(np.percentile(d.loc[prelim == "train", "resolution_hours"], 99))
    snapshot = df["created_ts"].max()
    cutoff = snapshot - pd.Timedelta(hours=WINDOW_HOURS)
    d = d[d["created_ts"] <= cutoff]
    flow["7_censoring_control"] = len(d)
    d = d[d["resolution_hours"] <= WINDOW_HOURS]
    flow["8_within_window"] = len(d)

    d = d.assign(split=temporal_split(d["created_ts"]), type_code_c=code.loc[d.index])
    for s in ("train", "val", "test"):
        flow[f"9_{s}"] = int((d["split"] == s).sum())
    flow.update({"p99_hours_train": round(p99, 1),
                 "pct_dropped_by_window": round(100 * (1 - flow["8_within_window"] / max(flow["7_censoring_control"], 1)), 1), "snapshot": snapshot.date(), "censor_cutoff": cutoff.date()})
    return d, flow


def main():
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    codes = type_codes()
    flows = {"bug": [], "all": []}
    parts = {"bug": [], "all": []}
    for inst in C.INSTANCES:
        df = pd.read_parquet(C.DATA_INTERIM / f"{inst}.parquet")
        df["created_ts"] = pd.to_datetime(df["created"], utc=True, format="ISO8601")
        df["resolutiondate_ts"] = pd.to_datetime(df["resolutiondate"], utc=True, format="ISO8601")
        for scope in ("bug", "all"):
            d, flow = clean_instance(df, inst, scope, codes)
            parts[scope].append(d)
            flows[scope].append(flow)
            print(f"{inst:14s} {scope:3s}: {flow['1_exported']:>7,} -> {flow['8_within_window']:>7,} "
                  f"(>1y dropped {flow['pct_dropped_by_window']}%, train p99={flow['p99_hours_train']:.0f} h, "
                  f"cutoff {flow['censor_cutoff']})", flush=True)

    for scope in ("bug", "all"):
        out = pd.concat(parts[scope], ignore_index=True)
        out.to_parquet(C.DATA_PROCESSED / f"issues_{scope}.parquet", index=False)
        print(f"issues_{scope}.parquet: {len(out):,} rows")
    flow = pd.DataFrame(flows["bug"] + flows["all"])
    flow.to_csv(C.TABLES / "flow_table.csv", index=False)


if __name__ == "__main__":
    main()
