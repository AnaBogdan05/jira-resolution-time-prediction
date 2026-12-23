# Running the experiments on a Slurm cluster

We ran the heavy steps on the university cluster (`fep.grid.pub.ro`, partitions `dgxh100` and `dgxa100`). Data preparation (steps 0–3, which need the local MongoDB) and table/figure generation run locally. The log of every job is in `results/logs/cluster_runs.md`.

## One-time setup
Put your cluster login in `cluster/sync.local` (not versioned): `HOST=<user>@fep.grid.pub.ro`.
```bash
cluster/sync.sh push-train            # code + processed features, texts, embeddings
ssh <user>@<cluster> 'bash ~/jira-resolution-time/cluster/setup_env.sh'
```
`setup_env.sh` installs the **same pinned library versions** as the local environment into `~/jira-resolution-time/.pylibs`, which is used inside the cluster's Apptainer container through `PYTHONPATH`.

## Jobs (submit from `~/jira-resolution-time`)
| Script | Resources | What |
|---|---|---|
| `submit_embed.sh` | 1 GPU | MiniLM sentence embeddings for all texts (about 2 min on an H100) |
| `submit_train.sh` | CPU job array, 28 tasks | within- and cross-organization experiments (protocol × scope × organization) |
| `submit_shap_ablation.sh [bug\|all]` | CPU | ablation (T5) and SHAP |
| `submit_shap_all.sh` | CPU | SHAP for the all-types scope |
| `submit_leakage.sh` | CPU | leakage experiment (needs `cluster/sync.sh push-leakage`) |
| `submit_finetune.sh` | 1 GPU | fine-tuned RoBERTa baseline |
| `submit_learning_curve.sh` | CPU | learning curve for RQ3 |
| `submit_llm.sh [args]` | 1 GPU (Qwen: `--gres=gpu:2 ... --tp 2`) | prompted LLMs (`04f_llm.py`); saves each finished condition and resumes if rerun |
| `submit_bench_gpu.sh` | 1 GPU | LightGBM CPU vs GPU benchmark (the pip build has no GPU support in this container) |

Each user could run only two jobs at a time, so the order was enforced with Slurm dependencies, for example `scontrol update JobId=<id> Dependency=after:<other>`.

## Results back to the laptop
```bash
cluster/sync.sh pull      # results/ (tables, predictions, SHAP, logs) and slurm-*.out
make figures              # regenerate all tables and figures from the pulled results
```
