"""Fine-tuned transformer baseline for RQ2 (within-organization), run on a GPU node.

Variants (same splits, test sets and label schemes as 04_train_eval.py):
  Text (fine-tuned)       : transformer fine-tuned end-to-end on the cleaned creation-time text
  Meta+Text (fine-tuned)  : the same transformer; its mean-pooled text representation is concatenated
                            with a small MLP encoding of the 24 creation-time metadata features
                            (median-imputed, log-transformed counts, standardised on train) and the
                            fused vector is classified. Trained end-to-end.
Training: AdamW (lr 2e-5 for the encoder, 1e-3 for the heads), linear schedule with 6% warm-up,
class-weighted cross-entropy, up to 3 epochs, best epoch chosen by validation macro-F1 (the test
split is used only once, for the final predictions). Seed 42.

Outputs: results/tables/metrics_within_<scope>_ft.csv, results/predictions/within_<scope>_ft.parquet
"""
import argparse
import importlib
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import config as C

T = importlib.import_module("04_train_eval")


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class MetaScaler:
    """Median imputation + missing indicators, log1p for count-like features, standardisation (train only)."""

    def fit(self, df, levels):
        self.levels = levels
        X = self._raw(df)
        self.med = X.median()
        X = self._log(X.fillna(self.med))
        self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        return self

    def _raw(self, df):
        X = df[T.NUM].astype(float).copy()
        for c in self.levels:
            X[f"type_code={c}"] = (df["type_code"] == c).astype(float)
        return X

    @staticmethod
    def _log(X):
        for c in T.COUNT_LIKE:
            X[c] = np.log1p(X[c].clip(lower=0))
        return X

    def transform(self, df):
        X = self._raw(df)
        miss = X[T.NUM].isna().astype(float).add_suffix("_missing")
        X = (self._log(X.fillna(self.med)) - self.mu) / self.sd
        return np.hstack([X.to_numpy(np.float32), miss.to_numpy(np.float32)])


class Net(nn.Module):
    def __init__(self, name, n_meta, n_classes=4):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        h = self.enc.config.hidden_size
        self.meta = nn.Sequential(nn.Linear(n_meta, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU()) \
            if n_meta else None
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h + (64 if n_meta else 0), n_classes))

    def forward(self, ids, mask, meta=None):
        out = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(out.dtype)
        z = (out * m).sum(1) / m.sum(1).clamp(min=1e-6)
        if self.meta is not None:
            z = torch.cat([z, self.meta(meta)], dim=1)
        return self.head(z)


def batches(n, bs, shuffle, rng):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def predict(net, enc, meta, bs, dev, amp):
    net.eval()
    out = []
    with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
        for b in batches(len(enc["input_ids"]), bs * 2, False, None):
            ids = enc["input_ids"][b].to(dev)
            mask = enc["attention_mask"][b].to(dev)
            mt = meta[b].to(dev) if meta is not None else None
            out.append(net(ids, mask, mt).float().argmax(1).cpu().numpy())
    return np.concatenate(out)


def run(tr, va, te, texts, scheme, edges, variant, args, dev, tok):
    seed_all(C.SEED)
    ytr, yva, yte = (T.to_class(d["resolution_hours"], edges) for d in (tr, va, te))
    enc = {k: tok(texts.loc[d["issue_id"]].tolist(), truncation=True, max_length=args.max_len, padding="max_length",
                  return_tensors="pt") for k, d in (("tr", tr), ("va", va), ("te", te))}
    meta = {k: None for k in enc}
    n_meta = 0
    if variant == "Meta+Text":
        sc = MetaScaler().fit(tr, sorted(tr["type_code"].unique()))
        meta = {k: torch.tensor(sc.transform(d)) for k, d in (("tr", tr), ("va", va), ("te", te))}
        n_meta = meta["tr"].shape[1]
    net = Net(args.model, n_meta).to(dev)
    counts = np.bincount(ytr, minlength=4)
    weights = torch.tensor(len(ytr) / (4 * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    enc_params = [p for n, p in net.named_parameters() if n.startswith("enc.")]
    head_params = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr}, {"params": head_params, "lr": 1e-3}],
                            weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(ytr) / args.bs))
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    amp = dev.type == "cuda"
    rng = np.random.default_rng(C.SEED)
    yt = torch.tensor(ytr)
    best, best_state, best_ep = -1.0, None, 0
    for ep in range(args.epochs):
        net.train()
        t0 = time.time()
        for b in batches(len(ytr), args.bs, True, rng):
            ids = enc["tr"]["input_ids"][b].to(dev)
            mask = enc["tr"]["attention_mask"][b].to(dev)
            mt = meta["tr"][b].to(dev) if meta["tr"] is not None else None
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                loss = loss_fn(net(ids, mask, mt).float(), yt[b].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        pva = predict(net, enc["va"], meta["va"], args.bs, dev, amp)
        f1 = f1_score(yva, pva, average="macro")
        print(f"      epoch {ep + 1}: val macro-F1 {f1:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if f1 > best:
            best, best_ep = f1, ep + 1
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    pte = predict(net, enc["te"], meta["te"], args.bs, dev, amp)
    return yte, pte, best, best_ep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scope", default="bug")
    ap.add_argument("--instances", nargs="*", default=C.INSTANCES)
    ap.add_argument("--schemes", nargs="*", default=["quartile", "fixed"])
    ap.add_argument("--variants", nargs="*", default=["Text", "Meta+Text"])
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--quick", action="store_true", help="smoke test: 300/100/100 issues per instance")
    ap.add_argument("--suffix", default="_ft")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={dev} model={args.model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    feats = pd.read_parquet(C.DATA_PROCESSED / f"features_{args.scope}.parquet")
    texts = pd.read_parquet(C.DATA_PROCESSED / "texts.parquet").set_index("issue_id")["text"]
    rows, preds = [], []
    for inst in args.instances:
        d = feats[feats["instance"] == inst]
        tr, va, te = (d[d["split"] == s] for s in ("train", "val", "test"))
        if args.quick:
            tr, va, te = tr.tail(300), va.head(100), te.head(100)
        print(f"[{inst}] train={len(tr):,} val={len(va):,} test={len(te):,}", flush=True)
        for scheme in args.schemes:
            edges = T.FIXED_EDGES if scheme == "fixed" else T.quartile_edges(tr["resolution_hours"])
            for variant in args.variants:
                t0 = time.time()
                yte, pte, vf1, ep = run(tr, va, te, texts, scheme, edges, variant, args, dev, tok)
                tag = {"protocol": "within", "scope": args.scope, "instance": inst, "scheme": scheme,
                       "featureset": f"{variant} (fine-tuned)", "model": "RoBERTa"}
                r = {**tag, "n_train": len(tr), "n_test": len(te), **T.metrics(yte, pte), "val_macro_f1": vf1,
                     "best_epoch": ep, "edges_hours": "|".join(f"{e:.1f}" for e in edges)}
                rows.append(r)
                preds.append(pd.DataFrame({"issue_id": te["issue_id"].values, **tag, "y_true": yte, "y_pred": pte}))
                print(f"    {scheme:8s} {variant:9s} test macro-F1 {r['macro_f1']:.3f} qwk {r['qwk']:.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    name = f"within_{args.scope}{args.suffix}{'_quick' if args.quick else ''}"
    for dpath in (C.TABLES, C.RESULTS / "predictions"):
        dpath.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(C.TABLES / f"metrics_{name}.csv", index=False)
    pd.concat(preds, ignore_index=True).to_parquet(C.RESULTS / "predictions" / f"{name}.parquet", index=False)
    print(f"Wrote metrics_{name}.csv")


if __name__ == "__main__":
    main()
