"""LLM baseline (RQ2/RQ3): an instruction-tuned LLM predicts the resolution-time class of each test bug
from the same creation-time information as the other models. Run on a GPU node with vLLM.

Conditions (same test sets, classes and label schemes as 04_train_eval.py):
  Text (LLM 0-shot)        : cleaned creation-time text only
  Meta+Text (LLM 0-shot)   : text + the creation-time metadata, rendered in words
  Meta+Text (LLM 8-shot)   : + the k most similar TRAINING bugs (MiniLM cosine) with their true class.
                             protocol "within": neighbours from the target's own training split;
                             protocol "cross" : neighbours from the training splits of the six other
                             organizations (the same training pool as the cross-organization models).
The class boundaries (in hours) are stated in the prompt: fixed (24 h, 7 d, 30 d) or the target's
training quartiles. Decoding: one token, greedy over the four answer letters (from the top-20 log-probs),
so every issue gets a valid class. No tuning on the test set; the prompt was fixed before the full run.

Outputs: results/tables/metrics_{within,cross}_<scope><suffix>.csv, results/predictions/{within,cross}_<scope><suffix>.parquet
(suffix _llm for Qwen3-30B-A3B, _llm_llama for Llama-3.1-8B)
"""
import argparse
import importlib
import time

import numpy as np
import pandas as pd

import config as C

T = importlib.import_module("04_train_eval")

LETTERS = ["A", "B", "C", "D"]
PRIORITY = {1: "Blocker", 2: "Critical", 3: "Major", 4: "Minor", 5: "Trivial"}
WEEKDAY = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SYSTEM = ("You are an experienced software engineering manager. You estimate, at the moment a bug report is "
          "filed in a Jira issue tracker, how long it will take until the bug is resolved (fixed). "
          "Answer with a single letter.")


def dur(h):
    if h < 48:
        return f"{h:.0f} hours"
    if h < 24 * 60:
        return f"{h / 24:.1f} days"
    return f"{h / 24 / 30.4:.1f} months"


def classes_text(edges):
    e = [dur(x) for x in edges]
    return (f"A: resolved within {e[0]}\nB: more than {e[0]}, up to {e[1]}\n"
            f"C: more than {e[1]}, up to {e[2]}\nD: more than {e[2]} (but within one year)")


def typical(log_h):
    return "unknown" if pd.isna(log_h) else dur(float(np.expm1(log_h)))


def render(r, text, meta, max_chars):
    t = text if len(text) <= max_chars else text[:max_chars] + " [...]"
    s = f"Text: {t}"
    if not meta:
        return s
    if r.priority_unset or pd.isna(r.priority_ord):
        prio = "not set"
    else:
        prio = PRIORITY.get(int(r.priority_ord), "unknown") + (" (default value)" if r.priority_is_default else "")
    yn = lambda v: "yes" if v else "no"
    return (f"{s}\nOrganization: {r.instance}; project: {r.project}\n"
            f"Priority at creation: {prio}; assigned at creation: {yn(r.has_assignee)}; "
            f"components: {r.n_components}; labels: {r.n_labels}; affected versions: {r.n_affects_versions}; "
            f"environment given: {yn(r.has_environment)}; stack trace: {yn(r.has_stacktrace)}; "
            f"code block: {yn(r.has_code_block)}\n"
            f"Created on a {WEEKDAY[int(r.created_weekday)]} at {int(r.created_hour)}:00\n"
            f"Project at creation: {int(r.project_backlog)} open issues, {int(r.project_created_30d)} issues "
            f"created in the last 30 days, {int(r.project_prior_resolved)} resolved so far "
            f"(typical resolution time {typical(r.project_prior_mean_log_hours)})\n"
            + ("Reporter: unknown" if pd.isna(r.reporter_prior_issues) else
               f"Reporter: {int(r.reporter_prior_issues)} earlier issues, {int(r.reporter_prior_resolved)} resolved "
               f"(typical resolution time {typical(r.reporter_prior_mean_log_hours)})"))


def build_prompt(r, text, meta, edges, shots):
    msg = f"Classes:\n{classes_text(edges)}\n\n"
    if shots:
        msg += "Similar earlier bugs, with their actual class:\n\n"
        for i, (sr, stext, sy) in enumerate(shots, 1):
            msg += f"Example {i}\n{render(sr, stext, meta, 300)}\nAnswer: {LETTERS[sy]}\n\n"
        msg += "New bug\n"
    else:
        msg += "Bug\n"
    msg += f"{render(r, text, meta, 1000)}\n\nWhich class (A, B, C or D)? Answer:"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}]


def neighbours(q, pool, k, chunk=4096):
    """Indices of the k most similar pool rows (cosine on L2-normalised embeddings) for each query row."""
    out = np.empty((len(q), k), dtype=np.int64)
    for i in range(0, len(q), chunk):
        s = q[i:i + chunk] @ pool.T
        top = np.argpartition(-s, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(s, top, 1), axis=1)
        out[i:i + chunk] = np.take_along_axis(top, order, 1)
    return out


def predict(llm, prompts, sp):
    outs = llm.chat(prompts, sp, use_tqdm=False)
    pred, missing = [], 0
    for o in outs:
        lp = o.outputs[0].logprobs[0]
        scores = [max((v.logprob for v in lp.values() if (v.decoded_token or "").strip() == x), default=-np.inf)
                  for x in LETTERS]
        if np.all(np.isinf(scores)):
            missing += 1
            pred.append(-1)
        else:
            pred.append(int(np.argmax(scores)))
    return np.array(pred), missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scope", default="bug")
    ap.add_argument("--instances", nargs="*", default=C.INSTANCES)
    ap.add_argument("--schemes", nargs="*", default=["quartile", "fixed"])
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--label", default="Qwen3-30B-A3B", help="model name in the result tables")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--quick", type=int, default=0, help="smoke test: first N test bugs per instance")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--suffix", default="_llm", help="output name suffix, one per model")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    feats = pd.read_parquet(C.DATA_PROCESSED / f"features_{args.scope}.parquet")
    texts = pd.read_parquet(C.DATA_PROCESSED / "texts.parquet").set_index("issue_id")["text"]
    emb = pd.read_parquet(C.DATA_PROCESSED / "emb_minilm.parquet").set_index("issue_id")
    emb = emb.loc[feats["issue_id"]].to_numpy(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    feats = feats.reset_index(drop=True)

    # each finished condition is saved at once; a rerun with the same arguments skips what is already there
    part_dir = C.RESULTS / "llm_partial" / f"{args.scope}{args.suffix}{'_quick' if args.quick else ''}"
    part_dir.mkdir(parents=True, exist_ok=True)

    llm = LLM(model=args.model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              tensor_parallel_size=args.tp, enable_prefix_caching=True, seed=C.SEED)
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20, seed=C.SEED)

    for inst in args.instances:
        tgt = feats[feats["instance"] == inst]
        te = tgt[tgt["split"] == "test"]
        if args.quick:
            te = te.head(args.quick)
        pools = {"within": tgt[tgt["split"] == "train"],
                 "cross": feats[(feats["instance"] != inst) & (feats["split"] == "train")]}
        nn = {p: neighbours(emb[te.index], emb[d.index], args.k) for p, d in pools.items()}
        for scheme in args.schemes:
            edges = T.FIXED_EDGES if scheme == "fixed" else T.quartile_edges(pools["within"]["resolution_hours"])
            yte = T.to_class(te["resolution_hours"], edges)
            conds = [("within", "Text (LLM 0-shot)", False, None),
                     ("within", "Meta+Text (LLM 0-shot)", True, None),
                     ("within", f"Meta+Text (LLM {args.k}-shot)", True, "within"),
                     ("cross", f"Meta+Text (LLM {args.k}-shot)", True, "cross")]
            for protocol, fs, meta, pool in conds:
                stem = f"{inst}__{scheme}__{protocol}__{fs.replace(' ', '_').replace('(', '').replace(')', '')}"
                if (part_dir / f"{stem}.csv").exists():
                    print(f"[{inst}] {scheme:8s} {protocol:6s} {fs:24s} already done, skipped", flush=True)
                    continue
                t0 = time.time()
                prompts = []
                for j, r in enumerate(te.itertuples()):
                    shots = None
                    if pool:
                        P = pools[pool]
                        nb = P.iloc[nn[pool][j][::-1]]  # most similar example last, next to the new bug
                        ynb = T.to_class(nb["resolution_hours"], edges)
                        shots = [(sr, texts[sr.issue_id], int(sy)) for sr, sy in zip(nb.itertuples(), ynb)]
                    prompts.append(build_prompt(r, texts[r.issue_id], meta, edges, shots))
                if inst == args.instances[0] and scheme == args.schemes[0]:
                    print("---- example prompt ----\n" + prompts[0][1]["content"] + "\n------------------------",
                          flush=True)
                p, missing = predict(llm, prompts, sp)
                p[p < 0] = 1  # never happened in the smoke test; logged below
                tag = {"protocol": protocol, "scope": args.scope, "instance": inst, "scheme": scheme,
                       "featureset": fs, "model": args.label}
                r = {**tag, "n_test": len(te), **T.metrics(yte, p), "n_unparsed": missing,
                     "edges_hours": "|".join(f"{e:.1f}" for e in edges), "seconds": round(time.time() - t0)}
                pd.DataFrame({"issue_id": te["issue_id"].values, **tag, "y_true": yte, "y_pred": p}).to_parquet(
                    part_dir / f"{stem}.parquet", index=False)
                pd.DataFrame([r]).to_csv(part_dir / f"{stem}.csv", index=False)  # written last = condition done
                print(f"[{inst}] {scheme:8s} {protocol:6s} {fs:24s} macro-F1 {r['macro_f1']:.3f} "
                      f"qwk {r['qwk']:.3f} unparsed {missing} ({r['seconds']}s)", flush=True)

    collect(part_dir, args)


def collect(part_dir, args):
    """Merges every finished condition (also from earlier, interrupted runs) into the usual output files."""
    rows = pd.concat([pd.read_csv(f) for f in sorted(part_dir.glob("*.csv"))], ignore_index=True)
    preds = pd.concat([pd.read_parquet(f.with_suffix(".parquet")) for f in sorted(part_dir.glob("*.csv"))],
                      ignore_index=True)
    for protocol in ("within", "cross"):
        name = f"{protocol}_{args.scope}{args.suffix}{'_quick' if args.quick else ''}"
        rows[rows["protocol"] == protocol].to_csv(C.TABLES / f"metrics_{name}.csv", index=False)
        preds[preds["protocol"] == protocol].to_parquet(C.RESULTS / "predictions" / f"{name}.parquet", index=False)
        print(f"Wrote metrics_{name}.csv ({(rows['protocol'] == protocol).sum()} conditions)", flush=True)


if __name__ == "__main__":
    main()
