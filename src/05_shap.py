"""SHAP explanations (RQ4) for LightGBM, within-organization, Meta and Meta+Emb.

For each instance: refit LightGBM with the hyperparameters tuned in 04_train_eval.py, then compute
TreeExplainer SHAP values (multiclass: one value per feature and class) on a random sample of the
test split (seed 42, up to --n-explain issues). For Meta+Emb, the SHAP values of the 384 embedding
dimensions are summed per issue and class into one group, "text semantics", before taking |.|.
One-hot type_code columns are summed into "type_code".

Outputs
  results/tables/shap_importance_<scope>.csv   mean |SHAP| per (instance, featureset, scheme, class, feature)
  results/shap/<scope>_<instance>_<featureset>_<scheme>.npz   grouped SHAP values + feature values (beeswarm)
"""
import argparse
import importlib
import json

import numpy as np
import pandas as pd
import shap

import config as C

T = importlib.import_module("04_train_eval")
CLASS_NAMES = ["Immediate", "Fast", "Normal", "Long"]


def group_of(col):
    if col.startswith("emb_"):
        return "text semantics"
    if col.startswith("type_code="):
        return "type_code"
    return col


def grouped(values, cols):
    """values: (n, n_features, n_classes) -> (n, n_groups, n_classes), groups in first-seen order."""
    groups = list(dict.fromkeys(group_of(c) for c in cols))
    idx = {g: [i for i, c in enumerate(cols) if group_of(c) == g] for g in groups}
    return np.stack([values[:, idx[g], :].sum(axis=1) for g in groups], axis=1), groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="bug")
    ap.add_argument("--instances", nargs="*", default=C.INSTANCES)
    ap.add_argument("--feature-sets", nargs="*", default=["Meta", "Meta+Emb"])
    ap.add_argument("--schemes", nargs="*", default=["quartile"])
    ap.add_argument("--n-explain", type=int, default=2000)
    args = ap.parse_args()
    out_dir = C.RESULTS / "shap"
    out_dir.mkdir(parents=True, exist_ok=True)

    feats, texts, emb = T.load(args.scope, quick=False)
    rows = []
    for inst in args.instances:
        best = json.loads((C.LOGS / f"best_params_within_{args.scope}_{inst}.json").read_text())[inst]
        d = feats[feats["instance"] == inst]
        tr, va, te = (d[d["split"] == s] for s in ("train", "val", "test"))
        te_s = te.sample(min(args.n_explain, len(te)), random_state=C.SEED)
        for fs in args.feature_sets:
            fz = T.Featurizer(fs, C.SEED).fit(tr, texts, emb)
            Xtr, Xva, Xs = (fz.transform(x, texts, emb) for x in (tr, va, te_s))
            for scheme in args.schemes:
                edges = T.FIXED_EDGES if scheme == "fixed" else T.quartile_edges(tr["resolution_hours"])
                ytr, yva = (T.to_class(x["resolution_hours"], edges) for x in (tr, va))
                model = T.fit_lgbm(best[fs]["params"], Xtr, ytr, Xva, yva)
                sv = shap.TreeExplainer(model).shap_values(Xs)
                sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)  # (n, f, k)
                g, groups = grouped(sv, list(Xs.columns))
                gx = pd.DataFrame({grp: (Xs[[c for c in Xs.columns if group_of(c) == grp]].sum(axis=1)
                                         if grp not in ("text semantics",) else np.nan)
                                   for grp in groups})
                np.savez_compressed(out_dir / f"{args.scope}_{inst}_{fs}_{scheme}.npz", shap=g,
                                    groups=np.array(groups), x=gx.to_numpy(dtype=float),
                                    classes=np.array(CLASS_NAMES))
                mean_abs = np.abs(g).mean(axis=0)  # (groups, classes)
                for gi, grp in enumerate(groups):
                    for k, cname in enumerate(CLASS_NAMES):
                        rows.append({"scope": args.scope, "instance": inst, "featureset": fs, "scheme": scheme,
                                     "class": cname, "feature": grp, "mean_abs_shap": mean_abs[gi, k]})
                    rows.append({"scope": args.scope, "instance": inst, "featureset": fs, "scheme": scheme,
                                 "class": "all (sum)", "feature": grp, "mean_abs_shap": mean_abs[gi].sum()})
                top = sorted(zip(groups, mean_abs.sum(axis=1)), key=lambda x: -x[1])[:5]
                print(f"{inst:14s} {fs:9s} {scheme:8s} top: " + ", ".join(f"{a}={b:.3f}" for a, b in top), flush=True)
    pd.DataFrame(rows).to_csv(C.TABLES / f"shap_importance_{args.scope}.csv", index=False)
    print(f"Wrote shap_importance_{args.scope}.csv")


if __name__ == "__main__":
    main()
