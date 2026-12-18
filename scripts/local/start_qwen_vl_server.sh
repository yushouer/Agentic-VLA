#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/xyj/VoLoAgent"

unset LD_LIBRARY_PATH
unset LD_PRELOAD
unset PYTHONPATH
unset PYTHONHOME

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1

export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p results/day02/qwen_server

exec .venv-agent/bin/python -u \
    scripts/local/qwen_vl_server.py
