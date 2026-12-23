"""Ablation (table T5): remove one metadata feature group at a time (within-org, LightGBM, Meta).

Groups follow docs/feature_dictionary.md. Group "R" holds the features whose value at creation
depends on changelog reconstruction of multi-valued fields or assignee (possibly post-creation
if the changelog is incomplete). Hyperparameters are the ones tuned for (instance, Meta) in
04_train_eval.py (results/logs/best_params_within_<scope>_<instance>.json); no re-tuning.

Output: results/tables/ablation_<scope>.csv
"""
import argparse
import importlib
import json

import pandas as pd

import config as C

T = importlib.import_module("04_train_eval")

GROUPS = {
    "Triage": ["priority_ord", "priority_unset", "priority_is_default"],
    "R (reconstructed multi-valued / assignee)": ["n_components", "n_labels", "n_affects_versions", "has_assignee"],
    "Report": ["has_environment", "len_summary", "len_description", "n_words_description", "has_code_block",
               "n_urls", "has_stacktrace"],
    "Time": ["created_weekday", "created_hour"],
    "Context (project history)": ["project_backlog", "project_created_30d", "project_prior_issues",
                                  "project_prior_resolved", "project_prior_mean_log_hours"],
    "Reporter history": ["reporter_prior_issues", "reporter_prior_resolved", "reporter_prior_mean_log_hours"],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(T.NUM), "groups must partition the numeric features"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="bug")
    ap.add_argument("--instances", nargs="*", default=C.INSTANCES)
    ap.add_argument("--schemes", nargs="*", default=["quartile", "fixed"])
    args = ap.parse_args()
    feats, texts, emb = T.load(args.scope, quick=False)
    rows = []
    for inst in args.instances:
        params = json.loads((C.LOGS / f"best_params_within_{args.scope}_{inst}.json").read_text())[inst]["Meta"]["params"]
        d = feats[feats["instance"] == inst]
        tr, va, te = (d[d["split"] == s] for s in ("train", "val", "test"))
        fz = T.Featurizer("Meta", C.SEED).fit(tr, texts, emb)
        Xtr, Xva, Xte = (fz.transform(x, texts, emb) for x in (tr, va, te))
        for scheme in args.schemes:
            edges = T.FIXED_EDGES if scheme == "fixed" else T.quartile_edges(tr["resolution_hours"])
            ytr, yva, yte = (T.to_class(x["resolution_hours"], edges) for x in (tr, va, te))
            for name, drop in [("none (full Meta)", [])] + list(GROUPS.items()):
                cols = [c for c in Xtr.columns if c not in drop]
                m = T.fit_lgbm(params, Xtr[cols], ytr, Xva[cols], yva)
                r = {"scope": args.scope, "instance": inst, "scheme": scheme, "removed_group": name,
                     "n_features": len(cols), **T.metrics(yte, m.predict(Xte[cols]))}
                rows.append(r)
                print(f"{inst:14s} {scheme:8s} -{name:42s} macroF1={r['macro_f1']:.3f} qwk={r['qwk']:.3f}", flush=True)
    out = pd.DataFrame(rows)
    full = out[out["removed_group"] == "none (full Meta)"].set_index(["instance", "scheme"])
    for k in ("macro_f1", "qwk", "balanced_acc"):
        out[f"delta_{k}"] = out[k].values - full.loc[list(zip(out["instance"], out["scheme"])), k].values
    out.to_csv(C.TABLES / f"ablation_{args.scope}.csv", index=False)
    print(f"Wrote ablation_{args.scope}.csv")


if __name__ == "__main__":
    main()
