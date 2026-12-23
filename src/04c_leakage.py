"""Leakage experiment: how much do stored (final) values and post-creation activity inflate scores?

Same organizations, splits, test sets, models and hyperparameters as the within-organization
experiment (LightGBM tuned for (instance, Meta) in 04_train_eval.py; logistic regression with fixed
settings). Only the source of the metadata values changes:
  creation        : values reconstructed at creation time (the main pipeline)
  stored          : the same features computed from the dump's stored (final) values
                    (priority, issue type, components, labels, affected versions, assignee,
                    environment, summary/description length)
  stored+process  : stored + activity recorded after creation (comments, comment authors,
                    change-history entries, status changes, participants, fix versions,
                    hours to first change), as used by several prior studies
Text-pattern features (code blocks, URLs, stack traces) and history features keep their
creation-time values in all variants.

Output: results/tables/metrics_leakage_<scope>.csv, results/predictions/leakage_<scope>.parquet
"""
import argparse
import importlib
import json

import numpy as np
import pandas as pd

import config as C

T = importlib.import_module("04_train_eval")
CL = importlib.import_module("02_clean")

STORED_MAP = {  # creation-time column -> stored-value column
    "n_components": "n_components_final", "n_labels": "n_labels_final",
    "n_affects_versions": "n_versions_final", "has_assignee": "has_assignee_final",
    "has_environment": "has_environment_final", "len_summary": "len_summary_final",
    "len_description": "len_description_final", "n_words_description": "n_words_description_final",
}
PROCESS = ["n_comments", "n_comment_authors", "n_histories", "n_status_changes", "n_participants",
           "n_fixversions_final", "hours_to_first_change"]
VARIANTS = ["creation", "stored", "stored+process"]


def load_post(feats):
    codes = CL.type_codes()
    parts = []
    for inst in feats["instance"].unique():
        post = pd.read_parquet(C.DATA_INTERIM / f"{inst}_post.parquet")
        fin = pd.read_parquet(C.DATA_INTERIM / f"{inst}.parquet",
                              columns=["issue_id", "priority_final", "issuetype_final", "n_components_final"])
        # duplicated issue records in the dump are dropped as in 02_clean.py (keep first)
        m = post.drop_duplicates("issue_id").merge(fin.drop_duplicates("issue_id"), on="issue_id", how="inner")
        m["type_code_final"] = m["issuetype_final"].map(codes.get(inst, {})).fillna("Other")
        m["priority_default_name"] = C.PRIORITY_DEFAULT.get(inst, "Major")
        parts.append(m)
    return feats.merge(pd.concat(parts, ignore_index=True), on="issue_id", how="left", validate="one_to_one")


def variant_frame(d, variant):
    out = d.copy()
    if variant in ("stored", "stored+process"):
        out["priority_ord"] = d["priority_final"].map(C.PRIORITY_ORDINAL)
        out["priority_unset"] = out["priority_ord"].isna().astype(int)
        out["priority_is_default"] = (d["priority_final"] == d["priority_default_name"]).astype(int)
        out["type_code"] = d["type_code_final"]
        for c, s in STORED_MAP.items():
            out[c] = d[s]
    return out


def matrix(df, variant, cat_levels):
    X = df[T.NUM].astype(float).copy()
    for c in cat_levels:
        X[f"type_code={c}"] = (df["type_code"] == c).astype(float)
    if variant == "stored+process":
        for c in PROCESS:
            X[c] = df[c].astype(float)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="bug")
    ap.add_argument("--instances", nargs="*", default=C.INSTANCES)
    args = ap.parse_args()
    feats, texts, emb = T.load(args.scope, quick=False)
    feats = load_post(feats)
    missing = feats["n_histories"].isna().mean()
    print(f"post-creation values missing for {missing:.2%} of issues", flush=True)

    rows, preds = [], []
    for inst in args.instances:
        params = json.loads((C.LOGS / f"best_params_within_{args.scope}_{inst}.json").read_text())[inst]["Meta"]["params"]
        d = feats[feats["instance"] == inst]
        for variant in VARIANTS:
            v = variant_frame(d, variant)
            tr, va, te = (v[v["split"] == s] for s in ("train", "val", "test"))
            levels = sorted(tr["type_code"].unique())
            Xtr, Xva, Xte = (matrix(x, variant, levels) for x in (tr, va, te))
            for scheme in ("quartile", "fixed"):
                edges = T.FIXED_EDGES if scheme == "fixed" else T.quartile_edges(tr["resolution_hours"])
                ytr, yva, yte = (T.to_class(x["resolution_hours"], edges) for x in (tr, va, te))
                for model in ("LightGBM", "LogReg"):
                    if model == "LightGBM":
                        p = T.fit_lgbm(params, Xtr, ytr, Xva, yva).predict(Xte)
                    else:
                        p = T.logreg(list(Xtr.columns), C.SEED).fit(Xtr, ytr).predict(Xte)
                    tag = {"protocol": "leakage", "scope": args.scope, "instance": inst, "scheme": scheme,
                           "featureset": f"Meta ({variant})", "model": model}
                    rows.append({**tag, "n_train": len(tr), "n_test": len(te), **T.metrics(yte, p)})
                    preds.append(pd.DataFrame({"issue_id": te["issue_id"].values, **tag, "y_true": yte, "y_pred": p}))
            print(f"{inst:14s} {variant:15s} " + " ".join(
                f"{r['scheme'][:4]}/{r['model'][:5]}={r['macro_f1']:.3f}" for r in rows[-4:]), flush=True)
    for dpath in (C.TABLES, C.RESULTS / "predictions"):
        dpath.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(C.TABLES / f"metrics_leakage_{args.scope}.csv", index=False)
    pd.concat(preds, ignore_index=True).to_parquet(C.RESULTS / "predictions" / f"leakage_{args.scope}.parquet", index=False)
    print(f"Wrote metrics_leakage_{args.scope}.csv")


if __name__ == "__main__":
    main()
