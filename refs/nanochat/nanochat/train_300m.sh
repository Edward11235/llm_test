#!/usr/bin/env bash
set -euo pipefail
# ===========================================================================
# train_300m.sh — Train + SFT + Eval 300M Model (Standard & Hybrid)
# ===========================================================================
# Trains a d12 (~300M) model — both standard transformer and Liquid AI hybrid.
# The d12 scale is where nanochat shows things "just work" (286M).
#
# Usage:
#   ./train_300m.sh hybrid     # Liquid hybrid (9 conv + 3 attn)
#   ./train_300m.sh standard   # Standard transformer (12 attn)
#   ./train_300m.sh both       # Both, sequentially
# ===========================================================================

cd "$(cd "$(dirname "$0")" && pwd)"
PYTHON=".venv/bin/python3"
[ ! -f "$PYTHON" ] && PYTHON=".venv/bin/python3.10"

echo "=== d12 (~300M) Training ==="
echo "Python: $($PYTHON --version)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"

# d12 config: depth=12, aspect_ratio=64, head_dim=128 → 286M params
DEPTH=12
ASPECT=64
HEADDIM=128
SEQ_LEN=2048
BATCH=16        # Try 16 first. If OOM, change to 8.
SFT_BATCH=16
SFT_STEPS=500

# Hybrid layout: 9 conv + 3 attn (25% attention)
HYBRID_LAYOUT="CCCACCCACCCA"

train_one() {
    local TAG=$1
    local LAYER_TYPE=$2  # "standard" or a hybrid layout string
    local RUN_NAME="${TAG}_12"

    HYBRID_ARG=""
    if [ "$LAYER_TYPE" != "standard" ]; then
        HYBRID_ARG="--hybrid-layout $LAYER_TYPE"
    fi

    echo
    echo "============================================================"
    echo " Phase 1: PRETRAIN $TAG (d12)"
    echo "============================================================"

    WANDB_MODE=offline $PYTHON -m scripts.base_train \
        --run="${RUN_NAME}_pt" \
        --depth=$DEPTH --aspect-ratio=$ASPECT --head-dim=$HEADDIM \
        --max-seq-len=$SEQ_LEN --device-batch-size=$BATCH \
        --window-pattern=L --target-param-data-ratio=12 \
        --eval-every=500 --core-metric-every=-1 --save-every=500 \
        --model-tag="$RUN_NAME" \
        $HYBRID_ARG

    # Find last checkpoint step
    local CKPT_DIR="${HOME}/.cache/nanochat/base_checkpoints/${RUN_NAME}"
    local FINAL_STEP=$(ls "$CKPT_DIR"/model_*.pt 2>/dev/null | grep -oP 'model_\K[0-9]+' | sort -n | tail -1)
    echo "Last checkpoint: step $FINAL_STEP"

    echo
    echo "============================================================"
    echo " Phase 2: SFT $TAG"
    echo "============================================================"

    WANDB_MODE=offline $PYTHON -m scripts.chat_sft \
        --run="${RUN_NAME}_sft" \
        --model-tag="$RUN_NAME" --model-step=$FINAL_STEP \
        --device-batch-size=$SFT_BATCH --num-iterations=$SFT_STEPS \
        --save-every=1000 \
        $HYBRID_ARG

    echo
    echo "============================================================"
    echo " Phase 3: CORE EVAL $TAG"
    echo "============================================================"

    WANDB_MODE=offline $PYTHON -m scripts.base_eval \
        --model-tag="$RUN_NAME" --device-batch-size=$SFT_BATCH \
        --max-per-task=500

    echo "=== $TAG DONE ==="
}

case "${1:-both}" in
    hybrid)
        train_one "liquid_300m" "$HYBRID_LAYOUT"
        ;;
    standard)
        train_one "standard_300m" "standard"
        ;;
    both)
        echo "Will train both models (~3 hours total)"
        train_one "liquid_300m" "$HYBRID_LAYOUT"
        train_one "standard_300m" "standard"
        echo
        echo "=== FINAL COMPARISON ==="
        echo "Liquid Hybrid CORE:"
        grep -h "CORE metric:" ~/.cache/nanochat/base_eval/*liquid_300m*.csv 2>/dev/null || echo "pending"
        echo "Standard Transformer CORE:"
        grep -h "CORE metric:" ~/.cache/nanochat/base_eval/*standard_300m*.csv 2>/dev/null || echo "pending"
        ;;
    *)
        echo "Usage: ./train_300m.sh hybrid|standard|both"
        ;;
esac
