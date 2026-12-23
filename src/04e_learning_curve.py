"""Learning curve for RQ3: how much local history does a new organization need?

For each target organization, on its usual temporal TEST split (identical to Tables 4 and T4):
  local-N   : train only on the target's N most recent training issues
  cross     : train only on the other six organizations' training splits (no target data)
  pooled-N  : train on the other organizations' training splits plus the target's N most recent
              training issues
N in {100, 250, 500, 1000, 2500, 5000, all}. Metadata features only. Fixed cut-off classes
(organization-independent, the primary scheme for RQ3).
Models: LightGBM with one fixed configuration for every N (no early stopping, so that very small
local samples need no validation split) and logistic regression (local only).

Output: results/tables/metrics_lc_<scope>.csv
"""
import argparse
import importlib

import lightgbm as lgb
import numpy as np
import pandas as pd

import config as C

T = importlib.import_module("04_train_eval")
SIZES = [100, 250, 500, 1000, 2500, 5000, None]  # None = all training issues
LGB_FIXED = dict(objective="multiclass", num_class=4, class_weight="balanced", n_estimators=200,
                 learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.8, reg_lambda=1.0, random_state=C.SEED, n_jobs=-1, verbose=-1)


def X_of(df, levels):
    X = df[T.NUM].astype(float).copy()
    for c in levels:
        X[f"type_code={c}"] = (df["type_code"] == c).astype(float)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="bug")
    ap.add_argument("--instances", nargs="*", default=C.INSTANCES)
    args = ap.parse_args()
    feats = pd.read_parquet(C.DATA_PROCESSED / f"features_{args.scope}.parquet")
    levels = sorted(feats["type_code"].unique())
    rows = []
    for inst in args.instances:
        tgt = feats[feats["instance"] == inst]
        ttr = tgt[tgt["split"] == "train"].sort_values("created_ts")
        te = tgt[tgt["split"] == "test"]
        src = feats[(feats["instance"] != inst) & (feats["split"] == "train")]
        yte = T.to_class(te["resolution_hours"], T.FIXED_EDGES)
        Xte = X_of(te, levels)

        def fit_eval(train, model):
            y = T.to_class(train["resolution_hours"], T.FIXED_EDGES)
            if len(np.unique(y)) < 2:
                return None
            X = X_of(train, levels)
            if model == "LightGBM":
                m = lgb.LGBMClassifier(**LGB_FIXED).fit(X, y)
            else:
                m = T.logreg(list(X.columns), C.SEED).fit(X, y)
            return T.metrics(yte, m.predict(Xte))

        base = {"scope": args.scope, "instance": inst, "scheme": "fixed", "n_test": len(te)}
        r = fit_eval(src, "LightGBM")
        rows.append({**base, "setting": "cross", "model": "LightGBM", "n_local": 0, **r})
        for n in SIZES:
            local = ttr if n is None else ttr.tail(n)
            if n is not None and n > len(ttr):
                continue
            nl = len(local)
            for model in ("LightGBM", "LogReg"):
                r = fit_eval(local, model)
                if r:
                    rows.append({**base, "setting": "local", "model": model, "n_local": nl, **r})
            r = fit_eval(pd.concat([src, local]), "LightGBM")
            rows.append({**base, "setting": "pooled", "model": "LightGBM", "n_local": nl, **r})
            print(f"{inst:14s} N={nl:>6} " + " ".join(f"{x['setting']}/{x['model'][:5]}={x['macro_f1']:.3f}"
                                                      for x in rows if x['instance'] == inst and x['n_local'] == nl),
                  flush=True)
    C.TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(C.TABLES / f"metrics_lc_{args.scope}.csv", index=False)
    print(f"Wrote metrics_lc_{args.scope}.csv")


if __name__ == "__main__":
    main()
