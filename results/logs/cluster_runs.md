# Compute runs

| Job | Where | Submitted | What | Status |
|---|---|---|---|---|
| 297221 | fep, dgxh100, 1 GPU | 2026-11-11 | embeddings smoke test (1,000 texts) | completed (36 s) |
| 297222 | fep, dgxh100, 1 GPU | 2026-11-11 | embeddings, all 271,680 texts → `emb_minilm.parquet` | completed (2 min 16 s) |
| 297270_4 | fep, dgx (CPU only, 8 CPUs) | 2026-11-11 | training smoke test (within/bug/MariaDB, --quick) | completed (56 s) |
| 297304_[0-20] | fep, dgx (CPU only, 8 CPUs) | 2026-11-11 | within bug, within all, cross bug (30 Optuna trials) | completed (all 21 tasks; cross bug 1 h 08 min to 2 h 28 min per organization) |
| 297304_[21-27] | — | 2026-11-11 | cross all | cancelled (briefly moved to laptop) |
| local | WSL laptop | 2026-11-11 | cross all | stopped by choice, no outputs (laptop may sleep; everything long runs on the cluster) |
| 297307_[21-27] | fep, dgx (CPU only, 8 CPUs) | 2026-11-11 | cross all (30 Optuna trials) | completed (all 7 tasks, 1 h 36 min to 4 h 19 min per organization; results pulled on 2026-11-12) |
| 297308 | fep, dgxh100, 1 GPU | 2026-11-11 | LightGBM CPU vs GPU benchmark (cross-org, bug, Meta+Emb, 86,202 × 409) | completed: CPU 21.4 s / 300 rounds; GPU unavailable (no OpenCL device in vllm.sif; pip build has no CUDA learner) → stay on CPU |
| 297319 | fep, dgx (CPU only, 8 CPUs) | 2026-11-11 | ablation (T5) + SHAP (RQ4), bug scope; afterok on 297304_[0-6] | completed (2 min 39 s) |
| 297518 | fep, dgx (CPU only, 8 CPUs) | 2026-11-11 | SHAP for the all-types scope (Meta, Meta+Emb) | completed (1 min 53 s) |
| local | WSL laptop (needs local MongoDB) | 2026-11-11 | 01b_extract_postcreation.py: stored values + post-creation activity, 7 instances | completed (~10 min) |
| 297522 | fep, dgx (CPU only, 8 CPUs) | 2026-11-11 | leakage experiment (04c_leakage.py, bug scope); local smoke test on MariaDB: creation 0.337, stored 0.352, stored+process 0.483 macro-F1 | failed after 3 s (thematic mapping file not synced); resubmitted as 297530 |
| 297530 | fep, dgx (CPU only, 8 CPUs) | 2026-11-11 | leakage experiment, resubmitted; placed first in the queue with dependencies | completed (2 min 4 s) |
| 297525 | fep, dgx, 1 GPU | 2026-11-11 | fine-tuned RoBERTa-base (Text, Meta+Text), within-org, bug, both schemes (04d_finetune.py) | completed (24 min 17 s on dgxh100-precis-wn03, 1 H100) |
| 297526 | fep, dgx (CPU only, 8 CPUs) | 2026-11-11 | learning curve for RQ3 (04e_learning_curve.py, bug, fixed classes); local smoke test on MariaDB OK | completed (1 min 40 s) |
| — | — | 2026-11-11 | queue order encoded with Slurm dependencies: cross bug after start of 297518+297522; cross all after start of 297525+297526 | — |
| 298269 | fep, dgxh100, 1 GPU | 2026-11-12 | LLM smoke test (Qwen3-30B-A3B, 50 test bugs per organization) | cancelled: answers not parsed (token ids compared with letters); fixed |
| 298272 | fep, dgxh100, 1 GPU | 2026-11-12 | LLM smoke test, Qwen3-30B-A3B, after the fix | completed (4 min 54 s), 0 unparsed |
| 298273 | fep, dgxh100, 1 GPU | 2026-11-12 | LLM smoke test, Llama-3.1-8B | completed (2 min 58 s), 0 unparsed |
| 298277 | fep, dgxh100, 1 GPU | 2026-11-12 | LLM full run, Qwen3-30B-A3B | cancelled after ~20 min (projected ~7 h on one GPU); replaced by 298287 |
| 298278 | fep, dgxh100, 1 GPU | 2026-11-12 | LLM full run, Llama-3.1-8B (4 conditions × 2 schemes × 7 organizations) | completed (1 h 41 min), 0 unparsed |
| 298287 | fep, dgxh100, 2 GPUs (tensor parallel) | 2026-11-12 | LLM full run, Qwen3-30B-A3B | completed (1 h 06 min), 0 unparsed |

