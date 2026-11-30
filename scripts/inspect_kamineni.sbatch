#!/bin/bash
#SBATCH --job-name=kamineni-inspect
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
cd ~/evitime && .venv/bin/python scripts/inspect_kamineni.py --asr "${1:-medium}"
