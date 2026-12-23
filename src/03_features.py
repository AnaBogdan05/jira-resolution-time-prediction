"""Leakage-safe metadata features + cleaned texts (for TF-IDF in 04 and embeddings in 03b).

All features use only information available at issue creation time t:
  - field values reconstructed at creation (01_extract.py);
  - history features computed from events strictly before t, over the FULL instance export
    (all issue types, all resolutions), e.g. project backlog at t, reporter's prior issues.
Supervised transforms (TF-IDF/SVD fitting, class thresholds) are NOT done here: they are fitted
on the training split of each experiment in 04_train_eval.py.

Outputs:
  data/processed/features_<scope>.parquet  (ids, split, target, metadata features)
  data/processed/texts.parquet             (issue_id, text) for the union of both scopes
"""
import re

import numpy as np
import pandas as pd

import config as C

MAX_TOKENS = 256

# --- text cleaning ------------------------------------------------------------------------
RE_CODE = re.compile(r"\{(code|noformat)[^}]*\}.*?\{\1\}", re.S | re.I)
RE_FENCE = re.compile(r"```.*?```", re.S)
RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_LINK = re.compile(r"\[([^|\]]*)\|[^\]]*\]")          # [text|url] -> text
RE_IMG = re.compile(r"![^!\s]+!")                         # !image.png!
RE_MARKUP = re.compile(r"\{[a-z]+(:[^}]*)?\}|h[1-6]\.\s|[*_+^~]{1,2}(?=\w)|(?<=\w)[*_+^~]{1,2}|\|\||\|")
RE_WS = re.compile(r"\s+")
RE_STACK = re.compile(r"\bat [\w$.]+\([\w$.]*(?::\d+)?\)|Traceback \(most recent call last\)|\bException\b")


def clean_text(s: str) -> str:
    if not s:
        return ""
    s = RE_CODE.sub(" ", s)
    s = RE_FENCE.sub(" ", s)
    s = RE_LINK.sub(r"\1", s)
    s = RE_URL.sub(" ", s)
    s = RE_IMG.sub(" ", s)
    s = RE_MARKUP.sub(" ", s)
    return RE_WS.sub(" ", s).strip()


def truncate(s: str, n=MAX_TOKENS) -> str:
    return " ".join(s.split()[:n])


# --- time-aware history helpers ------------------------------------------------------------
def prior_sums(ev_key, ev_time, ev_val, q_key, q_time):
    """For each query (key, t): count and sum of ev_val over events with the same key and time < t."""
    ev = pd.DataFrame({"k": ev_key.values, "t": ev_time.values, "v": ev_val.values, "q": 1, "qi": -1})
    q = pd.DataFrame({"k": q_key.values, "t": q_time.values, "v": 0.0, "q": 0, "qi": np.arange(len(q_key))})
    f = pd.concat([ev, q], ignore_index=True).sort_values(["k", "t", "q"], kind="mergesort")
    # queries sort before events at equal (k, t) -> strictly-before semantics
    f["cnt"] = f.groupby("k", sort=False)["q"].cumsum()
    f["sum"] = f.groupby("k", sort=False)["v"].cumsum()
    r = f[f["q"] == 0].sort_values("qi")
    return r["cnt"].to_numpy(), r["sum"].to_numpy()


def history_features(full: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """full: all exported issues of one instance; d: eligible issues of that instance."""
    full = full.copy()
    full["hours"] = (full["resolutiondate_ts"] - full["created_ts"]).dt.total_seconds() / 3600
    ok = full["resolutiondate_ts"].notna() & (full["hours"] > 0) & \
        full["resolution"].fillna("").str.lower().isin(C.FIXED_LIKE)
    res = full[ok]
    resd = full[full["resolutiondate_ts"].notna()]
    one = lambda s: pd.Series(1.0, index=s.index)  # noqa: E731
    out = pd.DataFrame(index=d.index)
    t = d["created_ts"]

    # project backlog at t = created before t - resolved (any resolution) before t
    c_created, _ = prior_sums(full["project"], full["created_ts"], one(full), d["project"], t)
    c_resolved, _ = prior_sums(resd["project"], resd["resolutiondate_ts"], one(resd), d["project"], t)
    c_30d, _ = prior_sums(full["project"], full["created_ts"], one(full), d["project"], t - pd.Timedelta(days=30))
    out["project_backlog"] = c_created - c_resolved
    out["project_created_30d"] = c_created - c_30d
    out["project_prior_issues"] = c_created

    # reporter activity and resolution history
    r_created, _ = prior_sums(full["reporter"].fillna("?"), full["created_ts"], one(full), d["reporter"].fillna("?"), t)
    out["reporter_prior_issues"] = np.where(d["reporter"].isna(), np.nan, r_created)
    for key, name in (("reporter", "reporter"), ("project", "project")):
        n, s = prior_sums(res[key].fillna("?"), res["resolutiondate_ts"], np.log1p(res["hours"]),
                          d[key].fillna("?"), t)
        missing = d[key].isna().to_numpy()
        out[f"{name}_prior_resolved"] = np.where(missing, np.nan, n)
        out[f"{name}_prior_mean_log_hours"] = np.where(missing | (n == 0), np.nan, s / np.maximum(n, 1))
    return out


def metadata_features(d: pd.DataFrame, inst: str) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    pr = d["priority_c"]
    out["priority_ord"] = pr.map(C.PRIORITY_ORDINAL)
    out["priority_unset"] = out["priority_ord"].isna().astype(int)
    out["priority_is_default"] = (pr == C.PRIORITY_DEFAULT.get(inst, "Major")).astype(int)
    out["type_code"] = d["type_code_c"].fillna("Other")
    split = lambda s: s.fillna("").map(lambda x: len([v for v in x.split("|") if v]))  # noqa: E731
    out["n_components"] = split(d["components_c"])
    out["n_labels"] = split(d["labels_c"])
    out["n_affects_versions"] = split(d["versions_c"])
    out["has_assignee"] = d["assignee_c"].notna().astype(int)
    out["has_environment"] = d["environment_c"].fillna("").str.strip().ne("").astype(int)
    summ, desc = d["summary_c"].fillna(""), d["description_c"].fillna("")
    out["len_summary"] = summ.str.len()
    out["len_description"] = desc.str.len()
    out["n_words_description"] = desc.str.split().str.len().fillna(0)
    out["has_code_block"] = desc.str.contains(r"\{code|\{noformat|```", regex=True).astype(int)
    out["n_urls"] = desc.str.count(RE_URL.pattern)
    out["has_stacktrace"] = desc.str.contains(RE_STACK.pattern, regex=True).astype(int)
    out["created_weekday"] = d["created_ts"].dt.weekday
    out["created_hour"] = d["created_ts"].dt.hour
    return out


def main():
    texts = {}
    for scope in ("bug", "all"):
        issues = pd.read_parquet(C.DATA_PROCESSED / f"issues_{scope}.parquet")
        parts = []
        for inst, d in issues.groupby("instance", sort=False):
            full = pd.read_parquet(C.DATA_INTERIM / f"{inst}.parquet",
                                   columns=["project", "reporter", "created", "resolutiondate", "resolution"])
            full["created_ts"] = pd.to_datetime(full["created"], utc=True, format="ISO8601")
            full["resolutiondate_ts"] = pd.to_datetime(full["resolutiondate"], utc=True, format="ISO8601")
            f = pd.concat([metadata_features(d, inst), history_features(full, d)], axis=1)
            base = d[["issue_id", "instance", "project", "split", "created_ts", "resolution_hours", "n_reopened"]]
            parts.append(pd.concat([base, f], axis=1))
            for iid, s, ds in zip(d["issue_id"], d["summary_c"], d["description_c"]):
                if iid not in texts:
                    texts[iid] = truncate(clean_text(s or "") + " " + clean_text(ds or ""))
            print(f"{scope}/{inst}: {len(d):,} issues", flush=True)
        feats = pd.concat(parts, ignore_index=True)
        feats.to_parquet(C.DATA_PROCESSED / f"features_{scope}.parquet", index=False)
        print(f"features_{scope}.parquet: {feats.shape}")
    pd.DataFrame({"issue_id": list(texts), "text": list(texts.values())}).to_parquet(
        C.DATA_PROCESSED / "texts.parquet", index=False)
    print(f"texts.parquet: {len(texts):,} texts")


if __name__ == "__main__":
    main()
