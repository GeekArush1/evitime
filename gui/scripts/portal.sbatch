#!/bin/bash
#SBATCH --job-name=evitime-portal
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Model server + portal in one GPU job. Data and DB stay on Ada; open with the tunnel printed by start_portal.sh.
set -euo pipefail
ROOT=${EVITIME_HOME:-$HOME/evitime}   # repository clone on the cluster
cd "$ROOT/gui"
: "${EVITIME_DEMO_PW:?set EVITIME_DEMO_PW before sbatch (sbatch --export=ALL)}"
MODEL=${EVITIME_MODEL_PATH:-$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/* | head -1)}
export PYTHONPATH=src HF_HUB_OFFLINE=1 EVITIME_LLM_URL=http://127.0.0.1:8001 EVITIME_LLM_MODEL=qwen
PY=${EVITIME_PY:-$ROOT/.venv/bin/python}
$PY -m evitime.portal.llm_server --model "$MODEL" --port 8001 &
until curl -sf http://127.0.0.1:8001/v1/models >/dev/null; do sleep 5; done
if [ ! -f portal_data/portal.db ]; then
  $PY scripts/seed_portal.py --db portal_data/portal.db --kamineni data/kamineni --process
fi
hostname > logs/portal_node.txt
EVITIME_PORTAL_DATA=portal_data EVITIME_OCR=1 EVITIME_HOST=127.0.0.1 EVITIME_PORT=8000 $PY scripts/dev_portal.py
