"""All paper tables (CSV + LaTeX) and figures (PNG 300 dpi + PDF). Never edit outputs by hand.

Works with partial results: whatever metrics/predictions exist are used.

Tables  T0 flow (PRISMA-like), T1 dataset summary, T2 feature dictionary, T3 within-org,
        T4 cross-org + transfer gap, T4c all-types gap on bugs only, T5 ablation, plus statistical tests (Wilcoxon, McNemar).
Figures F1 pipeline, F2 resolution-time distributions, F3 confusion matrix, F4 within vs cross,
        F5 SHAP global importance, F6 SHAP top-feature stability heatmap, F7 SHAP beeswarm (Long class).
Confidence intervals: 1,000 bootstrap resamples of each test set (seed 42), percentile 95% CI.
For means across instances, each bootstrap draw resamples every instance independently.
"""
import glob
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import matplotlib.transforms as mt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from statsmodels.stats.contingency_tables import mcnemar  # noqa: E402

import config as C  # noqa: E402

B = 1000
CLASSES = ["Immediate", "Fast", "Normal", "Long"]
FS_ORDER = ["-", "Meta", "TFIDF", "Emb", "Meta+TFIDF", "Meta+Emb", "Text (fine-tuned)", "Meta+Text (fine-tuned)",
            "Text (LLM 0-shot)", "Meta+Text (LLM 0-shot)", "Meta+Text (LLM 8-shot)"]
LLMS = ["Llama-3.1-8B", "Qwen3-30B-A3B"]
MODEL_ORDER = ["Majority", "ProjectMedian", "LogReg", "RandomForest", "LightGBM", "RoBERTa"] + LLMS
# Figure style (approved 2026-11-11): Palatino (as the MDPI template), thin lines, warm colourblind-safe palette (validated:
# CVD separation and normal-vision floor pass for adjacent pairs; no blue by request).
TEAL, OCHRE, TERRA, PLUM = "#2a9d8f", "#e9a23b", "#d1603d", "#8e4a8a"
INK, INK2, INK3, RULE, SURFACE = "#1a1a1a", "#4d4d4d", "#8c8c8c", "#cfcfcf", "#ffffff"
SEQ = LinearSegmentedColormap.from_list("seq_teal", ["#ffffff", "#d4ece8", "#94cfc6", "#2a9d8f", "#1b6b61", "#0f3f39"])
DIV = LinearSegmentedColormap.from_list("div_teal_terra", [TEAL, "#e6e6e6", TERRA])
COL_W = 3.5  # single-column width (inches)

PRETTY = {
    "priority_ord": "Priority (ordinal)", "priority_unset": "Priority unset", "priority_is_default": "Priority left at default",
    "type_code": "Issue type", "n_components": "Components (count)", "n_labels": "Labels (count)",
    "n_affects_versions": "Affected versions (count)", "has_assignee": "Assigned at creation",
    "has_environment": "Environment filled", "len_summary": "Summary length", "len_description": "Description length",
    "n_words_description": "Description words", "has_code_block": "Code block in description", "n_urls": "URLs in description",
    "has_stacktrace": "Stack trace in description", "created_weekday": "Weekday created", "created_hour": "Hour created",
    "project_backlog": "Project: open backlog", "project_created_30d": "Project: issues in last 30 d",
    "project_prior_issues": "Project: past issues", "project_prior_resolved": "Project: past resolved",
    "project_prior_mean_log_hours": "Project: mean past resolution time",
    "reporter_prior_issues": "Reporter: past issues", "reporter_prior_resolved": "Reporter: past resolved",
    "reporter_prior_mean_log_hours": "Reporter: mean past resolution time", "text semantics": "Text semantics (embeddings)",
}
pretty = lambda f: PRETTY.get(f, f)  # noqa: E731


def tint(hexc, a=0.10):
    c = np.array([int(hexc[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - a * (1 - c))


# Palatino, matching the MDPI template (mathpazo): TeX Gyre Pagella ships with TeX Live.
PAGELLA_DIR = Path("/usr/share/texmf/fonts/opentype/public/tex-gyre")
for _f in sorted(PAGELLA_DIR.glob("texgyrepagella-*.otf")):
    font_manager.fontManager.addfont(str(_f))
FONT = "TeX Gyre Pagella" if any(PAGELLA_DIR.glob("texgyrepagella-*.otf")) else "serif"

plt.rcParams.update({
    "font.family": FONT, "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "grid.color": RULE, "grid.linewidth": 0.5,
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "legend.frameon": False,
})


# ------------------------------------------------------------------ io helpers
def _with_thousands_separators(df):
    """LaTeX copy of df in which integers of five or more digits get a comma (MDPI style: 38,314; 9780 unchanged)."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_integer_dtype(out[c]) and (out[c].abs() >= 10_000).any():
            out[c] = out[c].map(lambda v: f"{v:,}" if abs(v) >= 10_000 else str(v))
    return out


def save_table(df, name, caption, float_fmt="%.3f", index=False, column_format=None):
    """Writes CSV, a full LaTeX table (<name>.tex) and a bare tabular (<name>_tabular.tex) for the manuscript."""
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / f"{name}.csv", index=index)
    if column_format is None:  # keep numeric columns right-aligned after thousands separators turn them into text
        column_format = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in df.columns)
        if index:
            column_format = "l" + column_format
    kw = dict(index=index, float_format=float_fmt.__mod__, escape=True, column_format=column_format)
    tex = _with_thousands_separators(df)
    (C.TABLES / f"{name}.tex").write_text(tex.to_latex(caption=caption, label=f"tab:{name}", **kw))
    (C.TABLES / f"{name}_tabular.tex").write_text(tex.to_latex(**kw))
    print(f"  table {name}: {df.shape}")


def save_fig(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / f"{name}.png", facecolor=SURFACE)
    fig.savefig(C.FIGURES / f"{name}.pdf", facecolor=SURFACE)
    plt.close(fig)
    print(f"  figure {name}")


def read_many(pattern, reader):
    files = [f for f in sorted(glob.glob(str(pattern))) if "_quick" not in f]
    return pd.concat([reader(f) for f in files], ignore_index=True) if files else pd.DataFrame()


# ------------------------------------------------------------------ bootstrap metrics from confusion matrices
def metrics_from_cm(cm):
    """cm: (..., 4, 4) counts -> macro_f1, balanced_acc, qwk (vectorised over leading dims)."""
    cm = cm.astype(float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    row, col = cm.sum(-1), cm.sum(-2)
    prec = np.divide(tp, col, out=np.zeros_like(tp), where=col > 0)
    rec = np.divide(tp, row, out=np.zeros_like(tp), where=row > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    present = row > 0
    macro_f1 = f1.mean(-1)  # sklearn macro over labels [0..3] with zero_division=0
    bal = np.where(present, rec, 0).sum(-1) / np.maximum(present.sum(-1), 1)
    n = cm.sum((-1, -2))
    i, j = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    w = (i - j) ** 2 / 9.0
    expected = row[..., :, None] * col[..., None, :] / np.maximum(n, 1)[..., None, None]
    num, den = (w * cm).sum((-1, -2)), (w * expected).sum((-1, -2))
    qwk = 1 - np.divide(num, den, out=np.ones_like(num), where=den > 0)
    return macro_f1, bal, qwk


def boot_cms(y, p, rng):
    n = len(y)
    idx = rng.integers(0, n, size=(B, n))
    codes = (y * 4 + p)[idx]
    cms = np.zeros((B, 16))
    for b in range(B):
        cms[b] = np.bincount(codes[b], minlength=16)
    return cms.reshape(B, 4, 4)


def bootstrap_all(preds):
    """Per (protocol, scope, instance, scheme, featureset, model): point metrics + B bootstrap draws."""
    out, draws = [], {}
    keys = ["protocol", "scope", "instance", "scheme", "featureset", "model"]
    for k, g in preds.groupby(keys, sort=False):
        rng = np.random.default_rng(C.SEED)  # same resample indices for every model on a given test set
        y, p = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
        cm = np.bincount(y * 4 + p, minlength=16).reshape(4, 4)
        point = metrics_from_cm(cm)
        bd = metrics_from_cm(boot_cms(y, p, rng))
        draws[k] = np.stack(bd, axis=1)  # (B, 3)
        out.append({**dict(zip(keys, k)), "n_test": len(y), "macro_f1": point[0], "balanced_acc": point[1],
                    "qwk": point[2], "cm": cm})
    return pd.DataFrame(out), draws


def fmt_ci(v, lo, hi):
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def mean_with_ci(sub, draws):
    """Mean over instances of point metrics, with CI from per-draw means."""
    stack = np.stack([draws[tuple(r)] for r in sub[["protocol", "scope", "instance", "scheme", "featureset", "model"]]
                      .itertuples(index=False)], axis=0)  # (I, B, 3)
    m = stack.mean(0)
    pt = sub[["macro_f1", "balanced_acc", "qwk"]].mean().to_numpy()
    lo, hi = np.percentile(m, 2.5, axis=0), np.percentile(m, 97.5, axis=0)
    return pt, lo, hi


# ------------------------------------------------------------------ tables
def t0_flow():
    f = pd.read_csv(C.TABLES / "flow_table.csv")
    cols = ["instance", "scope", "1_exported", "2_in_scope", "3_resolved", "4_fixed_like", "5_positive_duration",
            "6_dedup", "7_censoring_control", "8_within_window", "9_train", "9_val", "9_test"]
    t = f[cols].rename(columns=lambda c: re.sub(r"^\d_", "", c).replace("_", " "))
    save_table(t, "T0_flow", "Issue filtering flow per instance and scope (counts after each step).", "%d")


def t1_dataset():
    rows = []
    for scope in ("bug", "all"):
        p = C.DATA_PROCESSED / f"features_{scope}.parquet"
        if not p.exists():
            continue
        f = pd.read_parquet(p, columns=["instance", "project", "split", "created_ts", "resolution_hours"])
        for inst in C.INSTANCES:
            d = f[f["instance"] == inst]
            if d.empty:
                continue
            cls = np.searchsorted([24.0, 168.0, 720.0], d["resolution_hours"], side="left")
            share = np.bincount(cls, minlength=4) / len(d) * 100
            rows.append({"scope": scope, "instance": inst, "issues": len(d), "projects": d["project"].nunique(),
                         "from": d["created_ts"].min().date(), "to": d["created_ts"].max().date(),
                         "median_h": d["resolution_hours"].median(),
                         "le1d_%": share[0], "le1w_%": share[1], "le1m_%": share[2], "gt1m_%": share[3],
                         "train": (d["split"] == "train").sum(), "val": (d["split"] == "val").sum(),
                         "test": (d["split"] == "test").sum()})
    t = pd.DataFrame(rows).rename(columns={"median_h": "median (h)", "le1d_%": "<=1d %", "le1w_%": "<=1w %",
                                         "le1m_%": "<=1m %", "gt1m_%": ">1m %"})
    save_table(t[t["scope"] == "bug"].drop(columns="scope"), "T1_dataset_bug",
               "Dataset summary per instance (Bug-only scope). Class shares use the fixed cut-offs.", "%.1f")
    save_table(t[t["scope"] == "all"].drop(columns="scope"), "T1_dataset_all",
               "Dataset summary per instance (all issue types). Class shares use the fixed cut-offs.", "%.1f")


def t2_features():
    md = (C.DOCS / "feature_dictionary.md").read_text()
    sec = md.split("## A. Metadata")[1].split("## B.")[0]
    rows = [[c.strip().strip("`") for c in line.strip().strip("|").split("|")]
            for line in sec.splitlines() if line.startswith("| `")]
    t = pd.DataFrame(rows, columns=["Feature", "Definition", "At creation?", "Group"])
    plain = {"*t*": "t", "−": "-", "…": "...", "`": "", "≤": "<=", "**": "", "*": ""}
    for col in t.columns:
        for k, v in plain.items():
            t[col] = t[col].str.replace(k, v, regex=False)
    t["Definition"] = (t["Definition"].str.replace(r"\s*\((?:D\d+|config[^)]*|e\.g\.[^)]*)\)", "", regex=True)
                       .str.replace(r"\s*;\s*NaN if none.*$", "", regex=True)
                       .map(lambda x: x if len(x) <= 150 else x[:150].rsplit(" ", 1)[0] + " ..."))
    save_table(t[["Feature", "Group", "At creation?", "Definition"]], "T2_features",
               "Metadata features (condensed; full definitions in docs/feature\\_dictionary.md).",
               column_format=r"l>{\raggedright\arraybackslash}p{1.3cm}>{\raggedright\arraybackslash}p{2.4cm}>{\raggedright\arraybackslash}p{7.4cm}")


def t3_within(res, draws):
    for scope in ("bug", "all"):
        for scheme in ("quartile", "fixed"):
            sub = res[(res["protocol"] == "within") & (res["scope"] == scope) & (res["scheme"] == scheme)
                      & ~res["model"].isin(LLMS)]  # LLMs have their own table (T9)
            if sub.empty:
                continue
            rows = []
            for (fs, model), g in sub.groupby(["featureset", "model"]):
                pt, lo, hi = mean_with_ci(g, draws)
                rows.append({"model": model, "featureset": fs, "instances": len(g),
                             "macro_f1": fmt_ci(pt[0], lo[0], hi[0]), "balanced_acc": fmt_ci(pt[1], lo[1], hi[1]),
                             "qwk": fmt_ci(pt[2], lo[2], hi[2]), "_f1": pt[0]})
            t = pd.DataFrame(rows)
            t["_m"] = t["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
            t["_f"] = t["featureset"].map({f: i for i, f in enumerate(FS_ORDER)})
            t = t.sort_values(["_m", "_f"]).drop(columns=["_m", "_f", "_f1", "instances"])
            t["featureset"] = t["featureset"].replace({"-": "--", "TFIDF": "TF-IDF", "Meta+TFIDF": "Meta+TF-IDF"})
            t = t.rename(columns={"model": "Model", "featureset": "Features", "macro_f1": "Macro-F1 [95% CI]",
                                  "balanced_acc": "Balanced accuracy [95% CI]", "qwk": "QWK [95% CI]"})
            save_table(t, f"T3_within_{scope}_{scheme}",
                       f"Within-organization results ({scope}, {scheme} classes): mean over instances, 95\\% bootstrap CI.")
            per = sub.drop(columns="cm").copy()
            per.to_csv(C.TABLES / f"T3_within_{scope}_{scheme}_per_instance.csv", index=False)


def best_config(res, scope, scheme):
    sub = res[(res["protocol"] == "within") & (res["scope"] == scope) & (res["scheme"] == scheme)
              & (res["featureset"] != "-") & ~res["model"].isin(LLMS)]  # LLMs are compared separately (T9)
    if sub.empty:
        return None
    full = sub.groupby(["featureset", "model"]).filter(lambda g: len(g) == sub["instance"].nunique())
    return full.groupby(["featureset", "model"])["macro_f1"].mean().sort_values(ascending=False)


def t9_llm(res, draws):
    """LLM baseline (Bug-only): mean macro-F1 and QWK with 95% CIs for every condition, both label schemes; the
    8-shot condition with neighbours from the target (within) and from the six other organizations (cross)."""
    rows = []
    for scheme in ("quartile", "fixed"):
        sub = res[(res["scope"] == "bug") & (res["scheme"] == scheme) & res["model"].isin(LLMS)]
        for (model, fs, protocol), g in sub.groupby(["model", "featureset", "protocol"]):
            if g["instance"].nunique() < 7:
                continue
            pt, lo, hi = mean_with_ci(g, draws)
            cond = fs.replace(" (LLM ", ", ").replace(")", "") + (" (examples from other orgs)" if protocol == "cross" else "")
            rows.append({"Classes": scheme.capitalize(), "Model": model, "Condition": cond,
                         "Macro-F1 [95% CI]": fmt_ci(pt[0], lo[0], hi[0]), "QWK [95% CI]": fmt_ci(pt[2], lo[2], hi[2]),
                         "_m": LLMS.index(model), "_c": (FS_ORDER.index(fs), protocol == "cross")})
    if not rows:
        return
    t = pd.DataFrame(rows).sort_values(["Classes", "_m", "_c"], ascending=[False, True, True]).drop(columns=["_m", "_c"])
    save_table(t, "T9_llm", "LLM baseline, Bug-only scope: mean over seven organizations with 95\\% bootstrap CIs.")


def t3c_long_class(preds):
    """Practical reading of the best within-organization model (Bug-only, quartile classes): how well it flags the
    slowest class (Long) and the fastest class (Immediate), per organization, next to the project-median baseline."""
    rows = []
    for (fs, model), label in [(("Meta+TFIDF", "LogReg"), "LogReg Meta+TF-IDF"), (("-", "ProjectMedian"), "Project median")]:
        g = preds[(preds["protocol"] == "within") & (preds["scope"] == "bug") & (preds["scheme"] == "quartile")
                  & (preds["featureset"] == fs) & (preds["model"] == model)]
        for inst, d in g.groupby("instance"):
            y, p = d["y_true"].to_numpy(), d["y_pred"].to_numpy()
            r = {"Model": label, "Organization": inst, "Long share": (y == 3).mean()}
            for c, name in [(3, "Long"), (0, "Immediate")]:
                tp, npred, ntrue = ((p == c) & (y == c)).sum(), (p == c).sum(), (y == c).sum()
                r[f"{name} precision"] = tp / npred if npred else 0.0
                r[f"{name} recall"] = tp / ntrue if ntrue else 0.0
            r["Flagged Long above median"] = ((p == 3) & (y >= 2)).sum() / max((p == 3).sum(), 1)
            r["Extreme confusions"] = (((p == 3) & (y == 0)) | ((p == 0) & (y == 3))).mean()
            rows.append(r)
    if not rows:
        return
    t = pd.DataFrame(rows)
    means = t.groupby("Model", sort=False).mean(numeric_only=True).reset_index().assign(Organization="Mean")
    t = pd.concat([t, means], ignore_index=True)
    save_table(t, "T3c_long_class",
               "Flagging the slowest and fastest bugs (within organization, Bug-only, quartile classes): precision and "
               "recall of the Long and Immediate classes, share of bugs flagged Long that take longer than the median, and "
               "share of predictions confusing the two extreme classes.")


def t4_cross(res, draws):
    out = []
    for scope in ("bug", "all"):
        for scheme in ("fixed", "quartile"):
            w = res[(res["protocol"] == "within") & (res["scope"] == scope) & (res["scheme"] == scheme)]
            c = res[(res["protocol"] == "cross") & (res["scope"] == scope) & (res["scheme"] == scheme)]
            if w.empty or c.empty:
                continue
            m = w.merge(c, on=["scope", "instance", "scheme", "featureset", "model"], suffixes=("_within", "_cross"))
            for _, r in m.iterrows():
                kw = ("within", scope, r["instance"], scheme, r["featureset"], r["model"])
                kc = ("cross", scope, r["instance"], scheme, r["featureset"], r["model"])
                gap = draws[kc] - draws[kw]  # paired: same resample indices on the same test set
                lo, hi = np.percentile(gap, [2.5, 97.5], axis=0)
                out.append({"scope": scope, "scheme": scheme, "instance": r["instance"], "featureset": r["featureset"],
                            "model": r["model"], "macro_f1_within": r["macro_f1_within"],
                            "macro_f1_cross": r["macro_f1_cross"], "gap_macro_f1": r["macro_f1_cross"] - r["macro_f1_within"],
                            "gap_macro_f1_lo": lo[0], "gap_macro_f1_hi": hi[0],
                            "qwk_within": r["qwk_within"], "qwk_cross": r["qwk_cross"],
                            "gap_qwk": r["qwk_cross"] - r["qwk_within"], "gap_qwk_lo": lo[2], "gap_qwk_hi": hi[2]})
    t = pd.DataFrame(out)
    if t.empty:
        return t
    t.to_csv(C.TABLES / "T4_cross_all_configs.csv", index=False)
    for scope in t["scope"].unique():
        for scheme in t["scheme"].unique():
            ranking = best_config(res, scope, scheme)
            if ranking is None:
                continue
            fs, model = ranking.index[0]
            s = t[(t["scope"] == scope) & (t["scheme"] == scheme) & (t["featureset"] == fs) & (t["model"] == model)]
            if s.empty:
                continue
            s = s[["instance", "macro_f1_within", "macro_f1_cross", "gap_macro_f1", "gap_macro_f1_lo", "gap_macro_f1_hi",
                   "qwk_within", "qwk_cross", "gap_qwk"]]
            s = pd.concat([s, pd.DataFrame([{"instance": "Mean", **s.drop(columns="instance").mean().to_dict()}])])
            s.to_csv(C.TABLES / f"T4_cross_{scope}_{scheme}_raw.csv", index=False)
            pretty = pd.DataFrame({
                "Organization": s["instance"],
                "Within": s["macro_f1_within"].map("{:.3f}".format),
                "Cross": s["macro_f1_cross"].map("{:.3f}".format),
                "Gap": s["gap_macro_f1"].map("{:+.3f}".format),
                "95% CI": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(s["gap_macro_f1_lo"], s["gap_macro_f1_hi"])],
                "QWK within": s["qwk_within"].map("{:.3f}".format),
                "QWK cross": s["qwk_cross"].map("{:.3f}".format),
                "QWK gap": s["gap_qwk"].map("{:+.3f}".format)})
            pretty.loc[pretty["Organization"] == "Mean", "95% CI"] = ""  # per-organization CIs only
            save_table(pretty, f"T4_cross_{scope}_{scheme}",
                       f"Cross-organization (leave-one-organization-out) vs within-organization, {model} {fs}, "
                       f"{scope}, {scheme} classes. Gap = cross - within (macro-F1); 95\\% paired bootstrap CI.",
                       column_format="lrrrcrrr")
    # summary over all configurations: mean gap, organizations significantly worse/better, Wilcoxon over organizations
    rows = []
    for (scope, scheme, fs, model), g in t[~t["model"].isin(LLMS)].groupby(["scope", "scheme", "featureset", "model"]):
        if fs == "-" or g["instance"].nunique() < 7:
            continue
        diff = g["gap_macro_f1"].values
        rows.append({"scope": scope, "Classes": scheme, "Model": model, "Features": fs,
                     "Within": g["macro_f1_within"].mean(), "Cross": g["macro_f1_cross"].mean(),
                     "Gap": diff.mean(), "Orgs worse": int((g["gap_macro_f1_hi"] < 0).sum()),
                     "Orgs better": int((g["gap_macro_f1_lo"] > 0).sum()),
                     "Wilcoxon p": wilcoxon(diff).pvalue if (diff != 0).any() else np.nan})
    if rows:
        summ = pd.DataFrame(rows)
        summ["Model"] = pd.Categorical(summ["Model"], [m for m in MODEL_ORDER if m in set(summ["Model"])], ordered=True)
        summ["Features"] = pd.Categorical(summ["Features"], [f for f in FS_ORDER if f in set(summ["Features"])], ordered=True)
        for scope in summ["scope"].unique():
            s = summ[summ["scope"] == scope].sort_values(["Classes", "Model", "Features"]).drop(columns="scope")
            s["Classes"] = s["Classes"].map({"fixed": "Fixed", "quartile": "Quartile"})
            s["Features"] = s["Features"].astype(str).str.replace("TFIDF", "TF-IDF")
            s["Gap"] = s["Gap"].map("{:+.3f}".format)
            s["Wilcoxon p"] = s["Wilcoxon p"].map("{:.3f}".format)
            save_table(s, f"T4b_cross_summary_{scope}",
                       f"Transfer gap (cross - within macro-F1) for every configuration, {scope} scope, mean over seven "
                       "organizations. Orgs worse/better: organizations whose 95\\% paired bootstrap CI of the gap lies "
                       "entirely below/above zero.", column_format="lllrrrrrr")
    return t


def t4c_cross_all_bug_subset(res, preds):
    """All-types scope, best Bug-only configuration (LogReg, Meta+TF-IDF, fixed classes): transfer gap on all
    test issues and on the test bugs only, next to the Bug-only gap. Separates the effect of training on all
    issue types from the effect of a different test population."""
    fs, model, scheme = "Meta+TFIDF", "LogReg", "fixed"
    p = preds[(preds["scope"] == "all") & (preds["scheme"] == scheme) & (preds["featureset"] == fs)
              & (preds["model"] == model)]
    if p.empty or res.empty:
        return
    types = pd.read_parquet(C.DATA_PROCESSED / "features_all.parquet", columns=["issue_id", "type_code"])
    is_bug = types.set_index("issue_id")["type_code"].eq(C.BUG_CODE)
    rows = []
    for inst, g in p.groupby("instance"):
        if set(g["protocol"]) != {"within", "cross"}:
            continue
        r = {"Organization": inst}
        for subset in ("all", "bugs"):
            f1 = {}
            for prot in ("within", "cross"):
                q = g[g["protocol"] == prot]
                if subset == "bugs":
                    q = q[q["issue_id"].map(is_bug).fillna(False).astype(bool)]
                cm = np.bincount(q["y_true"].to_numpy() * 4 + q["y_pred"].to_numpy(), minlength=16).reshape(4, 4)
                f1[prot] = float(metrics_from_cm(cm)[0])
            r[f"Gap ({subset})"] = f1["cross"] - f1["within"]
        b = res[(res["scope"] == "bug") & (res["instance"] == inst) & (res["scheme"] == scheme)
                & (res["featureset"] == fs) & (res["model"] == model)].set_index("protocol")["macro_f1"]
        r["Gap (Bug-only models)"] = b.get("cross", np.nan) - b.get("within", np.nan)
        rows.append(r)
    t = pd.DataFrame(rows)
    t.loc[len(t)] = {"Organization": "Mean", **t.drop(columns="Organization").mean().to_dict()}
    save_table(t, "T4c_cross_all_bug_subset",
               "Transfer gap (cross - within macro-F1), LogReg Meta+TF-IDF, fixed classes: all-types models on all "
               "test issues and on the test bugs only, and Bug-only models.", "%+.3f")


def t5_ablation():
    for scope in ("bug", "all"):
        p = C.TABLES / f"ablation_{scope}.csv"
        if not p.exists():
            continue
        a = pd.read_csv(p)
        t = (a.groupby(["scheme", "removed_group"])[["macro_f1", "delta_macro_f1", "qwk", "delta_qwk"]]
             .mean().reset_index().sort_values(["scheme", "delta_macro_f1"]))
        t["removed_group"] = t["removed_group"].replace({"none (full Meta)": "none (full metadata model)",
                                                         "R (reconstructed multi-valued / assignee)": "Reconstructed fields and assignee",
                                                         "Context (project history)": "Project history"})
        t = t.rename(columns={"scheme": "Classes", "removed_group": "Group removed", "macro_f1": "Macro-F1",
                              "delta_macro_f1": "Change in Macro-F1", "qwk": "QWK", "delta_qwk": "Change in QWK"})
        save_table(t, f"T5_ablation_{scope}",
                   f"Ablation (LightGBM, Meta, within-organization, {scope}): mean over instances when one group is removed.")


def t6_leakage(res, draws):
    """Inflation of scores when stored values / post-creation activity are used (paired bootstrap vs creation)."""
    sub = res[res["protocol"] == "leakage"]
    if sub.empty:
        return None
    rows = []
    for (scope, scheme, model), g in sub.groupby(["scope", "scheme", "model"]):
        base = g[g["featureset"] == "Meta (creation)"].set_index("instance")
        for fs in ("Meta (creation)", "Meta (stored)", "Meta (stored+process)"):
            v = g[g["featureset"] == fs].set_index("instance")
            common = base.index.intersection(v.index)
            if common.empty:
                continue
            dv = np.stack([draws[("leakage", scope, i, scheme, fs, model)] for i in common]).mean(0)
            db = np.stack([draws[("leakage", scope, i, scheme, "Meta (creation)", model)] for i in common]).mean(0)
            gap = dv - db
            lo, hi = np.percentile(gap, [2.5, 97.5], axis=0)
            rows.append({"scope": scope, "Classes": scheme, "Model": model, "Metadata values": fs[6:-1],
                         "Macro-F1": v.loc[common, "macro_f1"].mean(), "QWK": v.loc[common, "qwk"].mean(),
                         "Inflation Macro-F1": gap[:, 0].mean(), "CI low": lo[0], "CI high": hi[0],
                         "Inflation QWK": gap[:, 2].mean(),
                         "Orgs inflated": int((v.loc[common, "macro_f1"] > base.loc[common, "macro_f1"]).sum())})
    t = pd.DataFrame(rows)
    for scope in t["scope"].unique():
        save_table(t[t["scope"] == scope].drop(columns="scope"), f"T6_leakage_{scope}",
                   "Leakage experiment: scores with creation-time, stored and stored+process metadata (mean over "
                   "organizations); inflation relative to creation-time values with 95\\% paired bootstrap CI.")
    return t


def t7_learning_curve():
    p = C.TABLES / "metrics_lc_bug.csv"
    if not p.exists():
        return None
    lc = pd.read_csv(p)
    rows = []
    for inst, g in lc.groupby("instance"):
        cross = g[g["setting"] == "cross"]["macro_f1"].iloc[0]
        loc = g[(g["setting"] == "local") & (g["model"] == "LogReg")].sort_values("n_local")
        loc_gb = g[(g["setting"] == "local") & (g["model"] == "LightGBM")].sort_values("n_local")
        pool = g[g["setting"] == "pooled"].sort_values("n_local")
        reach = loc[loc["macro_f1"] >= cross]["n_local"]
        rows.append({"Organization": inst, "Others only": cross,
                     "LogReg, 500": loc.loc[loc["n_local"] == 500, "macro_f1"].squeeze() if (loc["n_local"] == 500).any() else np.nan,
                     "LogReg, all": loc["macro_f1"].iloc[-1], "LightGBM, all": loc_gb["macro_f1"].iloc[-1],
                     "Others + all local": pool["macro_f1"].iloc[-1],
                     "Issues to match": str(int(reach.min())) if len(reach) else "never"})
    t = pd.DataFrame(rows)
    num = t.drop(columns=["Organization", "Issues to match"]).mean()
    t = pd.concat([t, pd.DataFrame([{"Organization": "Mean", **num.to_dict(), "Issues to match": ""}])], ignore_index=True)
    save_table(t, "T7_learning_curve", "Learning curve (Bug-only, fixed classes, metadata only): macro-F1 of the cross-"
               "organization model (others only), of local models trained on the target's 500 most recent or all training issues, "
               "and of a model trained on the other organizations plus all local issues; Issues to match = smallest "
               "number of local issues for which local logistic regression matches the others-only model.",
               column_format="lrrrrrr")
    return lc


def stats_tests(res, preds):
    rows = []
    for scope in ("bug", "all"):
        for scheme in ("quartile", "fixed"):
            ranking = best_config(res, scope, scheme)
            if ranking is None or len(ranking) < 2:
                continue
            w = res[(res["protocol"] == "within") & (res["scope"] == scope) & (res["scheme"] == scheme)]
            pairs = [(ranking.index[0], ranking.index[1], "best vs second best")]
            for model in ("LightGBM", "LogReg"):
                if ((("Meta+Emb", model)) in ranking.index) and ((("Meta", model)) in ranking.index):
                    pairs.append((("Meta+Emb", model), ("Meta", model), f"RQ2: Meta+Emb vs Meta ({model})"))
                if ((("Meta+TFIDF", model)) in ranking.index) and ((("Meta", model)) in ranking.index):
                    pairs.append((("Meta+TFIDF", model), ("Meta", model), f"RQ2: Meta+TFIDF vs Meta ({model})"))
            for ft, other, lab in ((("Meta+Text (fine-tuned)", "RoBERTa"), ranking.index[0], "RQ2: fine-tuned Meta+Text vs best classical"),
                                   (("Text (fine-tuned)", "RoBERTa"), ("TFIDF", "LogReg"), "RQ2: fine-tuned Text vs TF-IDF (LogReg)"),
                                   (("Meta+Text (fine-tuned)", "RoBERTa"), ("Meta", "LightGBM"), "RQ2: fine-tuned Meta+Text vs Meta (LightGBM)")):
                if ft in ranking.index and other in ranking.index and ft != other:
                    pairs.append((ft, other, lab))
            have = set(map(tuple, w[["featureset", "model"]].drop_duplicates().to_numpy()))
            for llm in LLMS:
                for a, b, lab in (((("Meta+Text (LLM 8-shot)", llm)), ranking.index[0], f"LLM: 8-shot vs best classical ({llm})"),
                                  ((("Meta+Text (LLM 8-shot)", llm)), (("Meta+Text (LLM 0-shot)", llm)), f"LLM: 8-shot vs 0-shot ({llm})"),
                                  ((("Text (LLM 0-shot)", llm)), ("TFIDF", "LogReg"), f"LLM: 0-shot text vs TF-IDF LogReg ({llm})")):
                    if a in have and b in have:
                        pairs.append((a, b, lab))
            for a, b, label in pairs:
                fa = w[(w["featureset"] == a[0]) & (w["model"] == a[1])].set_index("instance")["macro_f1"]
                fb = w[(w["featureset"] == b[0]) & (w["model"] == b[1])].set_index("instance")["macro_f1"]
                common = fa.index.intersection(fb.index)
                diff = (fa[common] - fb[common])
                p = wilcoxon(fa[common], fb[common]).pvalue if len(common) >= 5 and (diff != 0).any() else np.nan
                # McNemar per instance on correctness
                mc = []
                for inst in common:
                    pa = preds[(preds.protocol == "within") & (preds.scope == scope) & (preds.scheme == scheme)
                               & (preds.instance == inst) & (preds.featureset == a[0]) & (preds.model == a[1])]
                    pb = preds[(preds.protocol == "within") & (preds.scope == scope) & (preds.scheme == scheme)
                               & (preds.instance == inst) & (preds.featureset == b[0]) & (preds.model == b[1])]
                    j = pa.merge(pb, on="issue_id", suffixes=("_a", "_b"))
                    ca, cb = j["y_pred_a"] == j["y_true_a"], j["y_pred_b"] == j["y_true_b"]
                    tbl = [[(ca & cb).sum(), (ca & ~cb).sum()], [(~ca & cb).sum(), (~ca & ~cb).sum()]]
                    mc.append(f"{inst}:{mcnemar(tbl, exact=False, correction=True).pvalue:.3g}")
                rows.append({"scope": scope, "scheme": scheme, "comparison": label, "A": " ".join(a[::-1]),
                             "B": " ".join(b[::-1]), "instances": len(common), "mean_diff_macro_f1": diff.mean(),
                             "wins_A": int((diff > 0).sum()), "wilcoxon_p": p, "mcnemar_p_per_instance": " ".join(mc)})
    if rows:
        save_table(pd.DataFrame(rows), "stats_tests",
                   "Paired comparisons: Wilcoxon signed-rank over instances (macro-F1) and McNemar per instance.", "%.4f")


# ------------------------------------------------------------------ figures
def f1_pipeline():
    phases = [("Data", TEAL, [("Public Jira Dataset v7", "16 organizations\n2.7M issues"),
                              ("Instance selection", "7 organizations\nApache: 34-project sample")]),
              ("Preparation", OCHRE, [("Creation-time values", "reconstructed from\nchange histories"),
                                      ("Filtering and splits", "365-day window\ntemporal 70/10/20 split")]),
              ("Modeling", TERRA, [("Features", "metadata, TF-IDF,\nMiniLM embeddings"),
                                    ("Classifiers", "LogReg, Random Forest,\nLightGBM (Optuna)")]),
              ("Analysis", PLUM, [("Evaluation", "within- vs cross-org,\nbootstrap CIs, paired tests"),
                                  ("Explainability", "SHAP, grouped\ntext features")])]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 2.6)
    ax.set_axis_off()
    w, h, n = 1.76, 0.8, 0
    for pi, (pname, col, steps) in enumerate(phases):
        x0 = pi * 2 + 0.06
        ax.add_patch(FancyBboxPatch((x0 - 0.04, 0.02), w + 0.08, 2.52, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=tint(col), ec="none"))
        ax.text(x0 + w / 2, 2.36, pname.upper(), fontsize=7.2, weight="bold", color=col, ha="center", va="center")
        for si, (t, b) in enumerate(steps):
            n += 1
            y = 1.26 - si * 1.14
            ax.add_patch(FancyBboxPatch((x0, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=SURFACE,
                                        ec=col, lw=0.9))
            ax.add_patch(Circle((x0 + 0.17, y + h - 0.18), 0.105, fc=col, ec="none", zorder=3))
            ax.text(x0 + 0.17, y + h - 0.18, str(n), fontsize=6.6, weight="bold", color=SURFACE, ha="center",
                    va="center", zorder=4)
            ax.text(x0 + 0.32, y + h - 0.18, t, fontsize=6.9, weight="bold", va="center")
            ax.text(x0 + 0.1, y + 0.27, b, fontsize=6.2, color=INK2, va="center", linespacing=1.35)
            if si == 1:
                ax.annotate("", xy=(x0 + w / 2, y + h), xytext=(x0 + w / 2, y + 1.14),
                            arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6, mutation_scale=6))
        if pi < 3:
            ym = (1.26 + 0.12 + h) / 2
            ax.annotate("", xy=(x0 + 2 - 0.05, ym), xytext=(x0 + w + 0.05, ym),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, mutation_scale=8))
    save_fig(fig, "F1_pipeline")


def f2_distributions():
    p = C.DATA_PROCESSED / "features_bug.parquet"
    if not p.exists():
        return
    f = pd.read_parquet(p, columns=["instance", "resolution_hours"])
    order = f.groupby("instance")["resolution_hours"].median().sort_values(ascending=False).index.tolist()
    data = [np.log10(f.loc[f["instance"] == i, "resolution_hours"].to_numpy()) for i in order]
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    xs = np.linspace(-1.6, 3.95, 400)
    for hh in (24, 168, 720):
        ax.axvline(np.log10(hh), color=INK3, lw=0.6, ls=(0, (2, 2)), zorder=0)
    for i, d in enumerate(data, start=1):
        kde = gaussian_kde(d, bw_method=0.2)(xs)
        kde = kde / kde.max() * 0.38
        ax.fill_between(xs, i, i + kde, color=TEAL, alpha=0.55, lw=0, zorder=2)
        ax.plot(xs, i + kde, color=TEAL, lw=0.8, zorder=2)
        q05, q1, med, q3, q95 = np.percentile(d, [5, 25, 50, 75, 95])
        ax.hlines(i - 0.08, q05, q95, color=INK2, lw=0.7, zorder=3)
        ax.add_patch(Rectangle((q1, i - 0.16), q3 - q1, 0.16, fc=SURFACE, ec=INK, lw=0.7, zorder=4))
        ax.vlines(med, i - 0.16, i, color=TERRA, lw=1.6, zorder=5)
    tr = mt.blended_transform_factory(ax.transAxes, ax.transData)
    for i, d in enumerate(data, start=1):
        ax.text(1.1, i, f"{10 ** np.median(d):.0f}", va="center", ha="right", fontsize=7, transform=tr)
    ax.text(1.1, len(order) + 0.98, "Median (h)", va="bottom", ha="right", fontsize=6.5, color=INK2, transform=tr)
    for hh, lab, dy in ((24, "1 day", 0.98), (168, "1 week", 0.6), (720, "1 month", 0.98)):
        ax.text(np.log10(hh), len(order) + dy, lab, ha="center", va="bottom", fontsize=6.5, color=INK2,
                bbox=dict(fc=SURFACE, ec="none", pad=0.6))
    ax.set_yticks(range(1, len(order) + 1), order)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-1, 0, 1, 2, 3, 4], ["0.1", "1", "10", "100", "1,000", "10,000"])
    ax.set_xlim(-1.6, 4.05)
    ax.set_ylim(0.65, len(order) + 1.35)
    ax.set_xlabel("Resolution time (hours, log scale)")
    save_fig(fig, "F2_resolution_distributions")


def f3_confusion(res):
    ranking = best_config(res, "bug", "quartile")
    if ranking is None:
        return
    fs, model = ranking.index[0]
    sub = res[(res.protocol == "within") & (res.scope == "bug") & (res.scheme == "quartile")
              & (res.featureset == fs) & (res.model == model)]
    cm = np.sum(np.stack(sub["cm"].to_list()), axis=0).astype(float)
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.0, 2.7))
    im = ax.imshow(norm, cmap=SEQ, vmin=0, vmax=max(0.6, norm.max()))
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color=SURFACE if norm[i, j] > 0.38 else INK, weight="bold" if i == j else "normal")
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.tick_params(length=0)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.set_label("Share of true class", fontsize=7)
    save_fig(fig, "F3_confusion_best")


def f4_within_vs_cross(t4, res):
    if t4 is None or t4.empty:
        return
    ranking = best_config(res, "bug", "fixed")
    if ranking is None:
        return
    fs, model = ranking.index[0]
    s = t4[(t4.scope == "bug") & (t4.scheme == "fixed") & (t4.featureset == fs) & (t4.model == model)]
    if s.empty:
        return
    s = s.sort_values("macro_f1_within")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.4), sharey=True)
    for ax, (mw, mc, lab) in zip(axes, [("macro_f1_within", "macro_f1_cross", "Macro-F1"),
                                        ("qwk_within", "qwk_cross", "Quadratic weighted kappa")]):
        y = np.arange(len(s))
        ax.hlines(y, s[[mw, mc]].min(axis=1), s[[mw, mc]].max(axis=1), color=RULE, lw=2.2, zorder=1)
        ax.scatter(s[mw], y, s=34, color=TEAL, edgecolor=SURFACE, lw=0.9, zorder=3, label="Within organization")
        ax.scatter(s[mc], y, s=34, color=TERRA, edgecolor=SURFACE, lw=0.9, zorder=3, marker="D",
                   label="Cross organization (unseen)")
        ax.set_yticks(y, s["instance"])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(lab)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.16), ncol=2, handletextpad=0.3, columnspacing=1.2)
    save_fig(fig, "F4_within_vs_cross")


def load_shap():
    p = C.TABLES / "shap_importance_bug.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def f5_shap_global(sh):
    if sh.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 3.0))
    for ax, fs in zip(axes, ["Meta", "Meta+Emb"]):
        d = sh[(sh.featureset == fs) & (sh["class"] == "all (sum)") & (sh.scheme == "quartile")]
        if d.empty:
            ax.set_axis_off()
            continue
        imp = d.groupby("feature")["mean_abs_shap"].mean().sort_values().tail(12)
        colors = [TERRA if f == "text semantics" else TEAL for f in imp.index]
        ax.barh([pretty(f) for f in imp.index], imp.values, color=colors, height=0.68)
        for i, v in enumerate(imp.values):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=6.5, color=INK2)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Mean |SHAP|, summed over classes")
        ax.set_title(f"LightGBM, {fs.replace('Emb', 'embeddings')}", loc="left", fontsize=8, weight="bold")
        ax.set_xlim(0, imp.values.max() * 1.18)
    fig.tight_layout(w_pad=3)
    save_fig(fig, "F5_shap_global")


def f6_shap_stability(sh):
    if sh.empty:
        return
    d = sh[(sh.featureset == "Meta") & (sh["class"] == "all (sum)") & (sh.scheme == "quartile")]
    if d.empty:
        return
    rank = d.pivot_table(index="feature", columns="instance", values="mean_abs_shap").rank(ascending=False)
    top = rank.mean(1).sort_values().head(12).index
    r = rank.loc[top, [i for i in C.INSTANCES if i in rank.columns]]
    fig, ax = plt.subplots(figsize=(COL_W * 1.45, 3.1))
    ax.imshow(-r.to_numpy(), cmap=SEQ, aspect="auto", vmin=-16, vmax=-1)
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            v = int(r.iat[i, j])
            ax.text(j, i, v, ha="center", va="center", fontsize=6.8, color=SURFACE if v <= 4 else INK)
    ax.set_xticks(range(r.shape[1]), r.columns, rotation=30, ha="right")
    ax.set_yticks(range(r.shape[0]), [pretty(f) for f in r.index])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, r.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, r.shape[0]), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=1.2)
    ax.tick_params(which="minor", length=0)
    save_fig(fig, "F6_shap_stability")


CHANGED_FIELDS = [("priority_changed", "Priority"), ("issuetype_changed", "Issue type"),
                  ("components_changed", "Components"), ("versions_changed", "Affected versions"),
                  ("labels_changed", "Labels"), ("assigned_changed", "Assigned (yes/no)"),
                  ("summary_changed", "Summary"), ("description_changed", "Description"),
                  ("environment_changed", "Environment")]


def f10_changed_after_creation():
    """Share of exported issues whose stored (final) value differs from the value at creation, per field and instance."""
    parts = []
    for inst in C.INSTANCES:
        p, q = C.DATA_INTERIM / f"{inst}.parquet", C.DATA_INTERIM / f"{inst}_post.parquet"
        if not p.exists():
            return
        d = pd.read_parquet(p).drop_duplicates("issue_id")
        if q.exists():  # assignment status at creation vs stored (set/unset only, not reassignment)
            post = pd.read_parquet(q, columns=["issue_id", "has_assignee_final"]).drop_duplicates("issue_id")
            d = d.merge(post, on="issue_id", how="left")
            at_c = (d["assignee_c"].notna() & (d["assignee_c"] != "")).astype(int)
            d["assigned_changed"] = at_c != d["has_assignee_final"]
        parts.append(d[["instance"] + [c for c, _ in CHANGED_FIELDS if c in d.columns]])
    d = pd.concat(parts, ignore_index=True)
    fields = [(c, n) for c, n in CHANGED_FIELDS if c in d.columns]
    tab = d.groupby("instance")[[c for c, _ in fields]].mean().T.reindex(columns=C.INSTANCES)
    tab["All"] = d[[c for c, _ in fields]].mean()
    tab.index = [n for _, n in fields]
    save_table((tab * 100).reset_index().rename(columns={"index": "Field"}), "T8_changed_after_creation",
               f"Share of exported issues (\\%, n = {len(d):,}) whose stored value differs from the value at creation.",
               float_fmt="%.1f")
    r = tab.to_numpy()
    fig, ax = plt.subplots(figsize=(COL_W * 1.55, 2.75))
    ax.imshow(r, cmap=SEQ, aspect="auto", vmin=0, vmax=0.65)
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            v = r[i, j] * 100
            ax.text(j, i, f"{v:.0f}" if v >= 1 else ("<1" if v > 0 else "0"), ha="center", va="center",
                    fontsize=6.8, color=SURFACE if r[i, j] >= 0.33 else INK,
                    fontweight="bold" if j == r.shape[1] - 1 else "normal")
    ax.set_xticks(range(r.shape[1]), list(tab.columns), rotation=30, ha="right")
    ax.set_yticks(range(r.shape[0]), list(tab.index))
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, r.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, r.shape[0]), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=1.2)
    ax.tick_params(which="minor", length=0)
    ax.axvline(r.shape[1] - 1.5, color=SURFACE, lw=4)
    save_fig(fig, "F10_changed_after_creation")


def f7_beeswarm():
    files = sorted(glob.glob(str(C.RESULTS / "shap" / "bug_*_Meta_quartile.npz")))
    if not files:
        return
    vals, xs, groups = [], [], None
    for fpath in files:
        z = np.load(fpath, allow_pickle=True)
        g = list(z["groups"])
        groups = groups or g
        k = CLASSES.index("Long")
        vals.append(pd.DataFrame(z["shap"][:, :, k], columns=g)[groups])
        xs.append(pd.DataFrame(z["x"], columns=g)[groups].rank(pct=True))  # within-instance percentile
    v, x = pd.concat(vals), pd.concat(xs)
    order = v.abs().mean().sort_values().tail(10).index
    fig, ax = plt.subplots(figsize=(COL_W, 3.1))
    rng = np.random.default_rng(C.SEED)
    for i, feat in enumerate(order):
        sv = v[feat].to_numpy()
        n = min(len(sv), 3000)
        sel = rng.choice(len(sv), n, replace=False)
        ax.scatter(sv[sel], i + rng.uniform(-0.28, 0.28, n), c=x[feat].to_numpy()[sel], cmap=DIV, vmin=0, vmax=1,
                   s=2.2, linewidths=0, rasterized=True)
    ax.axvline(0, color=INK3, lw=0.6)
    ax.set_yticks(range(len(order)), [pretty(f) for f in order])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("SHAP value for class Long (log-odds)")
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DIV), ax=ax, fraction=0.04, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"], fontsize=6.5)
    cb.set_label("Feature value (percentile within organization)", fontsize=6.5)
    cb.outline.set_visible(False)
    save_fig(fig, "F7_shap_beeswarm_long")


def f8_leakage(res):
    sub = res[(res["protocol"] == "leakage") & (res["scope"] == "bug") & (res["scheme"] == "quartile")
              & (res["model"] == "LightGBM")]
    if sub.empty:
        return
    piv = sub.pivot_table(index="instance", columns="featureset", values=["macro_f1", "qwk"])
    order = piv[("macro_f1", "Meta (creation)")].sort_values().index
    styles = [("Meta (creation)", "Creation-time values (ours)", TEAL, "o"),
              ("Meta (stored)", "Stored (final) values", OCHRE, "s"),
              ("Meta (stored+process)", "Stored values + post-creation activity", TERRA, "D")]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.5), sharey=True)
    for ax, (metric, lab) in zip(axes, [("macro_f1", "Macro-F1"), ("qwk", "Quadratic weighted kappa")]):
        y = np.arange(len(order))
        lo = piv[metric].loc[order].min(axis=1)
        hi = piv[metric].loc[order].max(axis=1)
        ax.hlines(y, lo, hi, color=RULE, lw=2.2, zorder=1)
        for fs, name, col, mk in styles:
            ax.scatter(piv[(metric, fs)].loc[order], y, s=32, color=col, marker=mk, edgecolor=SURFACE, lw=0.8,
                       zorder=3, label=name)
        ax.set_yticks(y, order)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(lab)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.2), ncol=3, handletextpad=0.3, columnspacing=1.2)
    save_fig(fig, "F8_leakage")


def f9_learning_curve(lc):
    if lc is None or lc.empty:
        return
    insts = [i for i in C.INSTANCES if i in set(lc["instance"])]
    fig, axes = plt.subplots(2, 4, figsize=(COL_W * 2, 3.6), sharey=True)
    styles = [("local", "LogReg", "Local (logistic regression)", TEAL, "o"),
              ("local", "LightGBM", "Local (LightGBM)", PLUM, "s"),
              ("pooled", "LightGBM", "Other organizations + local", TERRA, "D")]
    for ax, inst in zip(axes.flat, insts):
        g = lc[lc["instance"] == inst]
        cross = g[g["setting"] == "cross"]["macro_f1"].iloc[0]
        ax.axhline(cross, color=OCHRE, lw=1.2, ls=(0, (4, 2)), label="Other organizations only")
        for setting, model, name, col, mk in styles:
            d = g[(g["setting"] == setting) & (g["model"] == model)].sort_values("n_local")
            ax.plot(d["n_local"], d["macro_f1"], color=col, lw=1.1, marker=mk, ms=3.2, label=name)
        ax.set_xscale("log")
        ax.set_title(inst, fontsize=8, loc="left")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=6.5)
    for ax in axes.flat[len(insts):]:
        ax.set_axis_off()
    for ax in axes[:, 0]:
        ax.set_ylabel("Macro-F1")
    for ax in axes[1]:
        ax.set_xlabel("Local training issues (log)")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower right", bbox_to_anchor=(0.985, 0.08), fontsize=6.8)
    fig.tight_layout(h_pad=1.2, w_pad=0.6)
    save_fig(fig, "F9_learning_curve")


def main():
    print("Tables")
    t0_flow()
    t1_dataset()
    t2_features()
    metrics = read_many(C.TABLES / "metrics_*_*_*.csv", pd.read_csv)
    preds = read_many(C.RESULTS / "predictions" / "*.parquet", pd.read_parquet)
    res, draws, t4 = pd.DataFrame(), {}, None
    if not preds.empty:
        res, draws = bootstrap_all(preds)
        t3_within(res, draws)
        t3c_long_class(preds)
        t9_llm(res, draws)
        t4 = t4_cross(res, draws)
        t4c_cross_all_bug_subset(res, preds)
        stats_tests(res, preds)
        t6_leakage(res, draws)
    t5_ablation()
    lc = t7_learning_curve()
    print("Figures")
    f1_pipeline()
    f2_distributions()
    if not res.empty:
        f3_confusion(res)
        f4_within_vs_cross(t4, res)
        f8_leakage(res)
    f9_learning_curve(lc)
    sh = load_shap()
    f5_shap_global(sh)
    f6_shap_stability(sh)
    f7_beeswarm()
    f10_changed_after_creation()
    print(f"metrics files: {0 if metrics.empty else metrics.groupby(['protocol', 'scope']).instance.nunique().to_dict()}")


if __name__ == "__main__":
    main()
