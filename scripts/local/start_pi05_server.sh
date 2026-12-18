#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/xyj/openpi"

unset PYTHONPATH
unset PYTHONHOME
unset LD_LIBRARY_PATH
unset LD_PRELOAD

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export PYTHONFAULTHANDLER=1
export PYTHONUNBUFFERED=1

exec .venv/bin/python -X faulthandler -u -c '
import openpi.training.checkpoints
import torch
import runpy

runpy.run_path("scripts/serve_policy.py", run_name="__main__")
' \
    --port 8002 \
    policy:checkpoint \
    --policy.config=pi05_libero \
    --policy.dir="$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero"
