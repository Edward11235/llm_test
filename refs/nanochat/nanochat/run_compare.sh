#!/usr/bin/env bash
set -euo pipefail
# ============================================================================
# run_compare.sh — Full Pipeline: Pretrain + SFT + CORE Eval for Both Models
# ============================================================================
# Usage:
#   ./run_compare.sh hybrid      # Just Liquid AI hybrid
#   ./run_compare.sh baseline    # Just standard transformer
#   ./run_compare.sh all         # Both (2-3 hrs)
#   ./run_compare.sh results     # Show comparison
# ===========================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Use nanochat's .venv Python directly (no source activate - avoids PATH conflicts)
PYTHON=".venv/bin/python3"
if [ ! -f "$PYTHON" ]; then
    PYTHON=".venv/bin/python3.10"
fi
if [ ! -f "$PYTHON" ]; then
    echo "No Python found in .venv/bin/"
    exit 1
fi
echo "Python: $($PYTHON --version)"

# GPU check
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null | head -1 | awk '{print $1}')
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "GPU: $GPU_NAME ($GPU_MEM MiB)"

# Model config (d8 ~125M params)
DEPTH=8
ASPECT=64
HEADDIM=128
SEQ_LEN=2048
BATCH=39
SFT_BATCH=16
LAYOUT_HYBRID="CCACCCAC"  # 6 conv + 2 attn

# Check if patch is applied
$PYTHON -c "from nanochat.gpt import GatedConvBlock; print('GatedConvBlock OK')" 2>/dev/null || {
    echo "Applying Liquid AI patch..."
    $PYTHON patch_liquid_gpt.py
}

pretrain_and_sft() {
    local MODEL_TAG=$1
    local LAYOUT=$2
    local RUN_NAME="${MODEL_TAG}"

    # ---- Phase 1: Pretrain ----
    echo
    echo "========================================"
    echo " PRETRAIN: $RUN_NAME"
    echo "========================================"

    HYBRID_ARG=""
    if [ -n "$LAYOUT" ]; then
        HYBRID_ARG="--hybrid-layout $LAYOUT"
    fi

    $PYTHON -m scripts.base_train \
        --run="${RUN_NAME}_pt" \
        --depth=$DEPTH --aspect-ratio=$ASPECT --head-dim=$HEADDIM \
        --max-seq-len=$SEQ_LEN --device-batch-size=$BATCH \
        --window-pattern="L" --target-param-data-ratio=12 \
        --eval-every=500 --core-metric-every=-1 --save-every=500 \
        --model-tag="$RUN_NAME" \
        $HYBRID_ARG

    # Find final checkpoint step
    local CKPT_DIR="${HOME}/.cache/nanochat/base_checkpoints/${RUN_NAME}"
    local FINAL_STEP=$(ls "$CKPT_DIR"/checkpoint_*.pt 2>/dev/null | grep -oP 'checkpoint_\K[0-9]+' | sort -n | tail -1)
    echo "Final pretrain step: $FINAL_STEP"

    # ---- Phase 2: SFT ----
    echo
    echo "========================================"
    echo " SFT: $RUN_NAME"
    echo "========================================"

    $PYTHON -m scripts.chat_sft \
        --run="${RUN_NAME}_sft" \
        --model-tag="$RUN_NAME" --model-step=$FINAL_STEP \
        --device-batch-size=$SFT_BATCH --num-iterations=500 \
        --matmul-expert-every=100 --save-every=1000 \
        $HYBRID_ARG

    echo "=== $RUN_NAME complete! ==="
}

case "${1:-help}" in
    hybrid)
        pretrain_and_sft "liquid_d8" "$LAYOUT_HYBRID"
        echo "=== CORE Eval: Liquid Hybrid ==="
        $PYTHON -m scripts.base_eval --model-tag=liquid_d8 --device-batch-size=16 --max-per-task=500
        ;;
    baseline)
        pretrain_and_sft "baseline_d8" ""
        echo "=== CORE Eval: Standard Transformer ==="
        $PYTHON -m scripts.base_eval --model-tag=baseline_d8 --device-batch-size=16 --max-per-task=500
        ;;
    all)
        echo "Full comparison: Liquid hybrid vs Standard transformer"
        echo "  Liquid layout: $LAYOUT_HYBRID"
        echo "  GPU: $GPU_NAME ($GPU_MEM MiB)"
        pretrain_and_sft "liquid_d8" "$LAYOUT_HYBRID"
        pretrain_and_sft "baseline_d8" ""
        echo "=== CORE: Liquid Hybrid ==="
        $PYTHON -m scripts.base_eval --model-tag=liquid_d8 --device-batch-size=16 --max-per-task=500 | tee /tmp/core_liquid.txt
        echo "=== CORE: Standard Transformer ==="
        $PYTHON -m scripts.base_eval --model-tag=baseline_d8 --device-batch-size=16 --max-per-task=500 | tee /tmp/core_baseline.txt
        echo "=== COMPARISON ==="
        LIQUID=$(grep -oP 'CORE: \K[0-9.]+' /tmp/core_liquid.txt 2>/dev/null || echo "N/A")
        BASE=$(grep -oP 'CORE: \K[0-9.]+' /tmp/core_baseline.txt 2>/dev/null || echo "N/A")
        echo "  Liquid Hybrid: $LIQUID"
        echo "  Transformer:   $BASE"
        ;;
    results)
        echo "=== Results ==="
        for tag in liquid_d8 baseline_d8; do
            DIR="${HOME}/.cache/nanochat/base_checkpoints/${tag}"
            if [ -d "$DIR" ]; then
                echo "$tag: checkpoints exist"
                $PYTHON -m scripts.base_eval --model-tag=$tag --device-batch-size=16 --max-per-task=500 2>&1 | grep -E "CORE:|bpb:" || true
            else
                echo "$tag: not trained yet"
            fi
        done
        ;;
    *)
        echo "Usage: ./run_compare.sh hybrid|baseline|all|results"
        ;;
esac
