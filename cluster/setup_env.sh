#!/bin/bash
# One-time setup on fep.grid.pub.ro: install the SAME library versions as the local
# environment (requirements.lock.txt) into ~/jira-resolution-time/.pylibs, used via PYTHONPATH.
# Does not touch ~/pylibs (reserved for other projects).
set -euo pipefail
cd ~/jira-resolution-time
SIF=/export/projects/nlp/containers/vllm.sif
rm -rf .pylibs
apptainer exec "$SIF" python3 -m pip install --quiet --target .pylibs -r cluster/requirements-cluster.txt
PYTHONPATH=.pylibs apptainer exec "$SIF" python3 -c "
import numpy, pandas, sklearn, lightgbm, optuna, shap
print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'sklearn', sklearn.__version__,
      'lightgbm', lightgbm.__version__, 'optuna', optuna.__version__, 'shap', shap.__version__)"
