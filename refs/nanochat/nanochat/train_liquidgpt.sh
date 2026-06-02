#!/usr/bin/env bash
set -euo pipefail
# ===========================================================================
# train_liquidgpt.sh — Train LiquidGPT with nanochat pipeline
# ===========================================================================
# Uses LiquidFF (ODE-inspired gating from CfC paper) instead of ReLU² MLP.
# Fully compatible with nanochat's pretrain + SFT + CORE eval pipeline.
#
# Usage:
#   ./train_liquidgpt.sh          # d8 (~134M) — default
#   ./train_liquidgpt.sh 12       # d12 (~300M)
# ===========================================================================

cd "$(cd "$(dirname "$0")" && pwd)"
PYTHON=".venv/bin/python3"
[ ! -f "$PYTHON" ] && PYTHON=".venv/bin/python3.10"

DEPTH="${1:-8}"  # d8 = 134M, d12 = ~314M

# Auto-scale batch: d8 can handle 16, d12 needs 8
if [ "$DEPTH" -le 8 ]; then
    BATCH=16
else
    BATCH=8
fi

SFT_BATCH=8
SFT_STEPS=500
TAG="liquidgpt_d${DEPTH}"

echo "=== LiquidGPT d${DEPTH} ==="
echo "Python: $($PYTHON --version)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1

# ---- Phase 1: Pretrain ----
echo "=== Pretrain ==="
WANDB_MODE=offline $PYTHON -m scripts.base_train \
    --run="${TAG}_pt" --depth=$DEPTH --aspect-ratio=64 --head-dim=128 \
    --max-seq-len=2048 --device-batch-size=$BATCH --window-pattern=L \
    --target-param-data-ratio=12 --eval-every=500 --core-metric-every=-1 \
    --save-every=500 --model-tag="$TAG" --liquid-mlp

# Find final step
CKPT_DIR="${HOME}/.cache/nanochat/base_checkpoints/${TAG}"
FINAL_STEP=$(ls "$CKPT_DIR"/model_*.pt 2>/dev/null | grep -oP 'model_\K[0-9]+' | sort -n | tail -1)
echo "Last checkpoint: step $FINAL_STEP"

# ---- Phase 2: SFT ----
echo "=== SFT ==="
WANDB_MODE=offline $PYTHON -m scripts.chat_sft \
    --run="${TAG}_sft" --model-tag="$TAG" --model-step=$FINAL_STEP \
    --device-batch-size=$SFT_BATCH --num-iterations=$SFT_STEPS \
    --save-every=1000 --liquid-mlp

# ---- Phase 3: CORE Eval ----
echo "=== CORE Eval ==="
WANDB_MODE=offline $PYTHON -m scripts.base_eval \
    --model-tag="$TAG" --device-batch-size=$SFT_BATCH --max-per-task=500

echo "=== LiquidGPT d${DEPTH} Done! ==="
