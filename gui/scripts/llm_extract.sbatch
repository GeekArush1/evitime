#!/bin/bash
#SBATCH --job-name=evitime-llm
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# usage: sbatch scripts/llm_extract.sbatch <model_path> [n_patients]
source ~/miniconda3/etc/profile.d/conda.sh && conda activate codemix-llm-aug
ROOT=${EVITIME_HOME:-$HOME/evitime}   # repository clone on the cluster
cd "$ROOT/gui"
export HF_HUB_OFFLINE=1 PYTHONPATH=src
python scripts/run_llm_extract.py --model "$1" --n "${2:-30}"
