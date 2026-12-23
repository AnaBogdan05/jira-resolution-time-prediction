# Reproduce every table and figure of the paper from the public Public Jira Dataset dump.
# `make all` runs everything locally (CPU; the fine-tuning step uses a GPU if one is visible).
# The same steps were run on a Slurm cluster with the scripts in cluster/ (see cluster/README.md).
PY := .venv/bin/python
INSTANCES := Qt MongoDB Sakai Spring MariaDB JiraEcosystem Apache

.PHONY: all data experiments mongo restore inspect profile extract extract-post clean features embed \
        train-within train-cross ablation shap leakage finetune learning-curve llm figures paper overleaf

all: data experiments figures

# ---- data (needs Docker for MongoDB) ----
data: restore profile extract extract-post clean features embed
mongo:
	docker compose up -d mongo
restore: mongo
	bash src/restore_dump.sh
inspect:
	$(PY) src/00_inspect_schema.py
profile:
	$(PY) src/00b_profile_instances.py
extract:
	$(PY) src/01_extract.py
extract-post:
	$(PY) src/01b_extract_postcreation.py
clean:
	$(PY) src/02_clean.py
features:
	$(PY) src/03_features.py
embed:
	$(PY) src/03b_embed_text.py --input data/processed/texts.parquet --output data/processed/emb_minilm.parquet

# ---- experiments ----
experiments: train-within train-cross ablation shap leakage finetune learning-curve llm
train-within:
	for s in bug all; do for i in $(INSTANCES); do \
	  (cd src && ../$(PY) 04_train_eval.py --protocol within --scope $$s --instances $$i --suffix _$$i) || exit 1; done; done
train-cross:
	for s in bug all; do for i in $(INSTANCES); do \
	  (cd src && ../$(PY) 04_train_eval.py --protocol cross --scope $$s --instances $$i --suffix _$$i) || exit 1; done; done
ablation:
	cd src && ../$(PY) 04b_ablation.py --scope bug
shap:
	cd src && ../$(PY) 05_shap.py --scope bug && ../$(PY) 05_shap.py --scope all
leakage:
	cd src && ../$(PY) 04c_leakage.py --scope bug
finetune:
	cd src && ../$(PY) 04d_finetune.py --scope bug --model roberta-base
learning-curve:
	cd src && ../$(PY) 04e_learning_curve.py --scope bug
# prompted LLMs: need a GPU and vLLM (we used the cluster container, see cluster/submit_llm.sh)
llm:
	cd src && ../$(PY) 04f_llm.py --scope bug --tp 2
	cd src && ../$(PY) 04f_llm.py --scope bug --model meta-llama/Meta-Llama-3.1-8B-Instruct --label Llama-3.1-8B --suffix _llm_llama

# ---- outputs ----
figures:
	cd src && ../$(PY) 06_figures_tables.py
# Manuscript targets: the paper/ folder is kept locally and is not part of the public repository.
paper:
	$(MAKE) -C paper/mdpi
	$(MAKE) -C paper/latex
overleaf:
	bash paper/make_overleaf.sh
