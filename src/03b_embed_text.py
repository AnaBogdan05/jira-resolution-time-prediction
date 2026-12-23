"""Sentence embeddings (all-MiniLM-L6-v2, 384-d) for issue texts, cached to Parquet.

Runs on CPU locally or on a GPU node of the cluster (see cluster/README.md).
Input : Parquet with columns [issue_id, text] (written by 03_features.py)
Output: Parquet with columns [issue_id, emb_000 .. emb_383] (float32, L2-normalised)

Uses sentence-transformers if installed; otherwise reproduces the same model
(mean pooling over token embeddings + L2 normalisation) with plain transformers.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 256


def embed_st(texts, device, batch_size):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, device=device)
    model.max_seq_length = MAX_TOKENS
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        show_progress_bar=True, convert_to_numpy=True)


def embed_hf(texts, device, batch_size):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], padding=True, truncation=True,
                      max_length=MAX_TOKENS, return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(e, p=2, dim=1).cpu().numpy())
            if (i // batch_size) % 200 == 0:
                print(f"  {i + len(enc['input_ids']):,}/{len(texts):,}", flush=True)
    return np.vstack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="smoke test on the first N rows")
    args = ap.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_parquet(args.input, columns=["issue_id", "text"])
    if args.limit:
        df = df.head(args.limit)
    texts = df["text"].fillna("").astype(str).tolist()
    print(f"Embedding {len(texts):,} texts on {device}", flush=True)

    t0 = time.time()
    try:
        emb = embed_st(texts, device, args.batch_size)
        backend = "sentence-transformers"
    except ImportError:
        emb = embed_hf(texts, device, args.batch_size)
        backend = "transformers"
    emb = emb.astype(np.float32)
    print(f"Done with {backend} in {time.time() - t0:.0f}s, shape={emb.shape}", flush=True)

    cols = [f"emb_{i:03d}" for i in range(emb.shape[1])]
    out = pd.concat([df[["issue_id"]].reset_index(drop=True),
                     pd.DataFrame(emb, columns=cols)], axis=1)
    out.to_parquet(args.output, index=False)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
