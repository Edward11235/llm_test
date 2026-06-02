#!/usr/bin/env bash
WANDB_MODE=offline .venv/bin/python3 -m scripts.base_train \
    --run="${1:-liquid_d8}" --depth=8 --aspect-ratio=64 --head-dim=128 \
    --max-seq-len=2048 --device-batch-size=16 --window-pattern=L \
    --target-param-data-ratio=12 --eval-every=500 --core-metric-every=-1 \
    --save-every=500 --model-tag="${1:-liquid_d8}" --hybrid-layout=CCACCCAC
