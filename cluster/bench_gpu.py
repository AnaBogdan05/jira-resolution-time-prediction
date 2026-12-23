"""Benchmark LightGBM CPU vs GPU on the heaviest setting (cross-org, bug scope, Meta+Emb, held-out Qt)."""
import importlib
import sys
import time

sys.path.insert(0, "src")
import numpy as np  # noqa: E402
import lightgbm as lgb  # noqa: E402

m = importlib.import_module("04_train_eval")
feats, texts, emb = m.load("bug", quick=False)
src = feats[feats["instance"] != "Qt"]
tr, va = src[src["split"] == "train"], src[src["split"] == "val"]
edges = m.FIXED_EDGES
ytr, yva = m.to_class(tr["resolution_hours"], edges), m.to_class(va["resolution_hours"], edges)
fz = m.Featurizer("Meta+Emb", 42).fit(tr, texts, emb)
Xtr, Xva = fz.transform(tr, texts, emb), fz.transform(va, texts, emb)
print("X train", Xtr.shape, flush=True)
for device in ("cpu", "gpu", "cuda"):
    p = m.lgbm_params(None, 42)
    p.update(n_estimators=300, device_type=device)
    try:
        t0 = time.time()
        mdl = lgb.LGBMClassifier(**p).fit(Xtr, ytr)
        f1 = m.f1_score(yva, mdl.predict(Xva), average="macro")
        print(f"{device}: {time.time() - t0:.1f}s for 300 rounds, val macro-F1 {f1:.4f}", flush=True)
    except Exception as e:
        print(f"{device}: NOT AVAILABLE ({type(e).__name__}: {str(e)[:150]})", flush=True)
