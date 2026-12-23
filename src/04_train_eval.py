"""Within-organization (RQ1, RQ2) and cross-organization (RQ3) experiments.

Protocols
  within : per instance, temporal split train (oldest 70%) / val (next 10%) / test (latest 20%).
  cross  : leave-one-instance-out. Train = train splits of the other instances, val = their val
           splits, test = the held-out instance's TEST split (the same test set as `within`, so the
           transfer gap compares identical test issues).
Label schemes (D15)
  quartile : 4 classes cut at quartiles of resolution_hours on the TRAINING data of the experiment
             (cross: quartiles of the target instance's train split, so test labels equal `within`).
  fixed    : <=24 h, <=168 h, <=720 h, >720 h (organization-independent).
Feature sets: Meta, TFIDF, Emb, Meta+TFIDF, Meta+Emb.
Models: Majority, ProjectMedian, LogReg, RandomForest, LightGBM (Optuna on val only).

Outputs
  results/tables/metrics_<protocol>_<scope>.csv   one row per (instance, scheme, featureset, model)
  results/predictions/<protocol>_<scope>.parquet  test predictions (for bootstrap/McNemar/confusion)
  results/logs/best_params_<protocol>_<scope>.json
"""
import argparse
import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import config as C

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

CAT = ["type_code"]
NUM = ["priority_ord", "priority_unset", "priority_is_default", "n_components", "n_labels",
       "n_affects_versions", "has_assignee", "has_environment", "len_summary", "len_description",
       "n_words_description", "has_code_block", "n_urls", "has_stacktrace", "created_weekday",
       "created_hour", "project_backlog", "project_created_30d", "project_prior_issues",
       "project_prior_resolved", "project_prior_mean_log_hours", "reporter_prior_issues",
       "reporter_prior_resolved", "reporter_prior_mean_log_hours"]
COUNT_LIKE = ["len_summary", "len_description", "n_words_description", "n_urls", "project_backlog",
              "project_created_30d", "project_prior_issues", "project_prior_resolved",
              "reporter_prior_issues", "reporter_prior_resolved"]
FIXED_EDGES = [24.0, 168.0, 720.0]
FEATURE_SETS = ["Meta", "TFIDF", "Emb", "Meta+TFIDF", "Meta+Emb"]
MODELS = ["Majority", "ProjectMedian", "LogReg", "RandomForest", "LightGBM"]


# ---------------------------------------------------------------- labels & metrics
def quartile_edges(hours):
    return list(np.quantile(hours, [0.25, 0.5, 0.75]))


def to_class(hours, edges):
    return np.searchsorted(np.asarray(edges), np.asarray(hours), side="left").astype(int)  # <= edge -> lower class


def metrics(y, p):
    return {"macro_f1": f1_score(y, p, average="macro", labels=[0, 1, 2, 3], zero_division=0),
            "balanced_acc": balanced_accuracy_score(y, p),
            "qwk": cohen_kappa_score(y, p, weights="quadratic", labels=[0, 1, 2, 3])}


# ---------------------------------------------------------------- feature matrices
class Featurizer:
    """Builds X for a feature set; all fitted parts (TF-IDF, SVD, scaler, imputer) use train only."""

    def __init__(self, fs, seed):
        self.fs, self.seed = fs, seed

    def fit(self, df, texts, emb):
        self.use_meta = "Meta" in self.fs
        self.use_tfidf = "TFIDF" in self.fs
        self.use_emb = "Emb" in self.fs
        if self.use_tfidf:
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=20_000, min_df=2,
                                         sublinear_tf=True, dtype=np.float32)
            self.svd = TruncatedSVD(n_components=100, random_state=self.seed)
            self.svd.fit(self.tfidf.fit_transform(texts.loc[df["issue_id"]].values))
        if self.use_meta:
            self.cat_levels = sorted(df["type_code"].unique())
        return self

    def meta_frame(self, df):
        m = df[NUM].astype(float).copy()
        for c in self.cat_levels:
            m[f"type_code={c}"] = (df["type_code"] == c).astype(float)
        return m

    def transform(self, df, texts, emb):
        parts = []
        if self.use_meta:
            parts.append(self.meta_frame(df).reset_index(drop=True))
        if self.use_tfidf:
            z = self.svd.transform(self.tfidf.transform(texts.loc[df["issue_id"]].values))
            parts.append(pd.DataFrame(z, columns=[f"tfidf_svd_{i:03d}" for i in range(z.shape[1])]))
        if self.use_emb:
            parts.append(emb.loc[df["issue_id"]].reset_index(drop=True))
        return pd.concat(parts, axis=1)


def logreg(meta_cols, seed):
    log_cols = [c for c in meta_cols if c in COUNT_LIKE]
    other = [c for c in meta_cols if c not in COUNT_LIKE]
    pre = ColumnTransformer([
        ("log", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              FunctionTransformer(np.log1p), StandardScaler()), log_cols),
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), other),
    ])
    return make_pipeline(pre, LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))


def random_forest(seed):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=seed))


def lgbm_params(trial=None, seed=C.SEED):
    p = {"objective": "multiclass", "num_class": 4, "class_weight": "balanced", "random_state": seed,
         "n_jobs": -1, "verbose": -1, "n_estimators": 2000}
    if trial is None:
        p.update(learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.8, reg_lambda=1.0)
    else:
        p.update(learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                 num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
                 min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
                 subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True))
    return p


def fit_lgbm(params, Xtr, ytr, Xva, yva):
    m = lgb.LGBMClassifier(**params)
    m.fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def tune_lgbm(Xtr, ytr, Xva, yva, n_trials, seed):
    def objective(trial):
        m = fit_lgbm(lgbm_params(trial, seed), Xtr, ytr, Xva, yva)
        trial.set_user_attr("best_iter", int(m.best_iteration_ or m.n_estimators))
        return f1_score(yva, m.predict(Xva), average="macro")

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({k: v for k, v in lgbm_params(None, seed).items()
                         if k in ("learning_rate", "num_leaves", "min_child_samples", "subsample",
                                  "colsample_bytree", "reg_lambda")})
    study.optimize(objective, n_trials=n_trials)
    best = lgbm_params(None, seed)
    best.update(study.best_params)
    return best, study.best_value


# ---------------------------------------------------------------- experiment runner
def project_median_baseline(tr, ytr, te, default):
    med = pd.Series(ytr, index=tr.index).groupby(tr["project"].values).median().round().astype(int)
    return te["project"].map(med).fillna(default).astype(int).to_numpy()


def run_experiment(tr, va, te, texts, emb, scheme, edges, feature_sets, models, n_trials, seed, tag, cache):
    ytr, yva, yte = (to_class(d["resolution_hours"], edges) for d in (tr, va, te))
    rows, preds = [], []
    majority = int(np.bincount(ytr, minlength=4).argmax())

    def record(fs, model, p, extra=None):
        r = {**tag, "scheme": scheme, "featureset": fs, "model": model, "n_train": len(tr), "n_test": len(te),
             **metrics(yte, p), **(extra or {})}
        rows.append(r)
        preds.append(pd.DataFrame({"issue_id": te["issue_id"].values, **tag, "scheme": scheme,
                                   "featureset": fs, "model": model, "y_true": yte, "y_pred": p}))

    if "Majority" in models:
        record("-", "Majority", np.full(len(te), majority))
    if "ProjectMedian" in models:
        record("-", "ProjectMedian", project_median_baseline(tr, ytr, te, int(np.median(ytr))))

    for fs in feature_sets:
        if "Emb" in fs and emb is None:
            print(f"    skip {fs}: embeddings not available", flush=True)
            continue
        t0 = time.time()
        fz = Featurizer(fs, seed).fit(tr, texts, emb)
        Xtr, Xva, Xte = (fz.transform(d, texts, emb) for d in (tr, va, te))
        if "LogReg" in models:
            meta_cols = list(Xtr.columns)
            m = logreg(meta_cols, seed).fit(Xtr, ytr)
            record(fs, "LogReg", m.predict(Xte))
        if "RandomForest" in models:
            m = random_forest(seed).fit(Xtr, ytr)
            record(fs, "RandomForest", m.predict(Xte))
        if "LightGBM" in models:
            key = (tag.get("instance"), fs)
            if key in cache:  # reuse params tuned on the quartile scheme for the fixed scheme (D16)
                params, val_f1 = cache[key]
            else:
                params, val_f1 = tune_lgbm(Xtr, ytr, Xva, yva, n_trials, seed) if n_trials > 0 \
                    else (lgbm_params(None, seed), float("nan"))
                cache[key] = (params, val_f1)
            m = fit_lgbm(params, Xtr, ytr, Xva, yva)
            record(fs, "LightGBM", m.predict(Xte), {"val_macro_f1": val_f1, "best_iter": m.best_iteration_})
        print(f"    {scheme:8s} {fs:11s} done in {time.time() - t0:5.0f}s", flush=True)
    return rows, preds


def load(scope, quick):
    feats = pd.read_parquet(C.DATA_PROCESSED / f"features_{scope}.parquet")
    if quick:  # smoke test: 3,000 issues per instance, keeping the temporal order
        feats = feats.groupby("instance", group_keys=False).apply(
            lambda d: d.sort_values("created_ts").iloc[np.linspace(0, len(d) - 1, min(len(d), 3000)).astype(int)])
    texts = pd.read_parquet(C.DATA_PROCESSED / "texts.parquet").set_index("issue_id")["text"]
    emb_path = C.DATA_PROCESSED / "emb_minilm.parquet"
    emb = pd.read_parquet(emb_path).set_index("issue_id") if emb_path.exists() else None
    return feats, texts, emb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", choices=["within", "cross"], required=True)
    ap.add_argument("--scope", choices=["bug", "all"], default="bug")
    ap.add_argument("--trials", type=int, default=30, help="Optuna trials for LightGBM (0 = defaults)")
    ap.add_argument("--instances", nargs="*", default=C.INSTANCES)
    ap.add_argument("--feature-sets", nargs="*", default=FEATURE_SETS)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--schemes", nargs="*", default=["quartile", "fixed"])
    ap.add_argument("--quick", action="store_true", help="smoke test on 3k issues per instance")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    np.random.seed(C.SEED)
    for d in (C.TABLES, C.LOGS, C.RESULTS / "predictions"):
        d.mkdir(parents=True, exist_ok=True)
    feats, texts, emb = load(args.scope, args.quick)
    all_rows, all_preds, best = [], [], {}
    for inst in args.instances:
        tgt = feats[feats["instance"] == inst]
        te = tgt[tgt["split"] == "test"]
        if args.protocol == "within":
            tr, va = tgt[tgt["split"] == "train"], tgt[tgt["split"] == "val"]
        else:
            src = feats[feats["instance"] != inst]
            tr, va = src[src["split"] == "train"], src[src["split"] == "val"]
        print(f"[{args.protocol}/{args.scope}] {inst}: train={len(tr):,} val={len(va):,} test={len(te):,}", flush=True)
        cache = {}
        for scheme in args.schemes:
            if scheme == "fixed":
                edges = FIXED_EDGES
            elif args.protocol == "within":
                edges = quartile_edges(tr["resolution_hours"])
            else:  # D15: target-instance train quartiles so that test labels equal the within protocol
                edges = quartile_edges(tgt.loc[tgt["split"] == "train", "resolution_hours"])
            tag = {"protocol": args.protocol, "scope": args.scope, "instance": inst}
            rows, preds = run_experiment(tr, va, te, texts, emb, scheme, edges, args.feature_sets,
                                         args.models, args.trials, C.SEED, tag, cache)
            for r in rows:
                r["edges_hours"] = "|".join(f"{e:.1f}" for e in edges)
            all_rows += rows
            all_preds += preds
        best[inst] = {fs: {"params": p, "val_macro_f1": v} for (_, fs), (p, v) in cache.items()}

    name = f"{args.protocol}_{args.scope}{args.suffix}{'_quick' if args.quick else ''}"
    (C.RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(C.TABLES / f"metrics_{name}.csv", index=False)
    pd.concat(all_preds, ignore_index=True).to_parquet(C.RESULTS / "predictions" / f"{name}.parquet", index=False)
    (C.LOGS / f"best_params_{name}.json").write_text(json.dumps(best, indent=1, default=str))
    print(f"Wrote metrics_{name}.csv")


if __name__ == "__main__":
    main()
