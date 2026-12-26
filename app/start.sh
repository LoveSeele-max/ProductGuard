#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PG_PYTHON="${PG_PYTHON:-$HOME/miniconda3/envs/productguard-qwen/bin/python}"
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
exec ../productguard-workspace/gradio-env/bin/python -u app/studio.py
