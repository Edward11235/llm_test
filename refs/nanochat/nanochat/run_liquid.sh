#!/usr/bin/env bash
set -euo pipefail
# ============================================================================
# run_liquid.sh — Train Liquid AI Hybrid Architecture with nanochat pipeline
# ============================================================================
# Usage:
#   ./run_liquid.sh                # Train hybrid model (default: d8-equivalent)
#   ./run_liquid.sh baseline       # Train standard transformer for comparison
#   ./run_liquid.sh eval MODEL     # Run CORE eval on a trained model
# ===========================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Venv — from experiments/77M relative to project root
VENV="../../../experiments/77M/venv"
if [ -d "$VENV" ]; then
    source "$VENV/bin/activate"
else
    echo "Venv not found at $VENV"
    exit 1
fi

# Detect GPU
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null | head -1 | awk '{print $1}')
echo "GPU Memory: ${GPU_MEM}MiB"

# Step 1: Patch nanochat with GatedConvBlock
echo "=== Patching nanochat GPT with Liquid AI GatedConvBlock ==="
python3 patch_liquid_gpt.py
echo

# Model config for d8-equivalent (126M params)
# 8 layers, 6 conv + 2 attention
DEPTH=8
ASPECT_RATIO=64
HEAD_DIM=128
SEQ_LEN=2048

# For comparison: standard transformer vs hybrid
MODE="${1:-hybrid}"

if [ "$MODE" = "baseline" ]; then
    # Standard transformer: all attention layers
    RUN_NAME="baseline_d8"
    HYBRID_LAYOUT=""  # empty = standard transformer (all attention)
    echo "=== Training Standard Transformer (d8, ~126M) ==="
else
    # Hybrid: 6 conv layers + 2 attention layers
    # Layout: C C A C C C A C  (2 attn layers at positions 2 and 6)
    RUN_NAME="liquid_d8"
    HYBRID_LAYOUT="CCACCCAC"
    echo "=== Training Liquid AI Hybrid (d8, 6 conv + 2 attn) ==="
    echo "  Layout: $HYBRID_LAYOUT"
fi

# Compute batch size for 16GB VRAM
# d8 with 2048 seq_len: batch=39 for transformer
# Hybrid uses less memory (no KV cache for conv layers), so we can use bigger batch
# Let's auto-compute
DEVICE_BATCH=39
if [ "$MODE" = "hybrid" ]; then
    # Conv blocks use ~60% of attention memory, so we can increase batch
    DEVICE_BATCH=48
fi

echo "  Batch: $DEVICE_BATCH | Seq len: $SEQ_LEN | Depth: $DEPTH"
echo

# Train using nanochat's base_train with our custom hybrid model
python3 -m scripts.base_train \
    --run="$RUN_NAME" \
    --depth=$DEPTH \
    --aspect-ratio=$ASPECT_RATIO \
    --head-dim=$HEAD_DIM \
    --max-seq-len=$SEQ_LEN \
    --device-batch-size=$DEVICE_BATCH \
    --window-pattern="L" \
    --target-param-data-ratio=12 \
    --eval-every=250 \
    --core-metric-every=500 \
    --core-metric-max-per-task=200 \
    --save-every=500 \
    --embedding-lr=0.3 \
    --unembedding-lr=0.008 \
    --matrix-lr=0.02 \
    --weight-decay=0.28 \
    --warmup-steps=40 \
    --model-tag="$RUN_NAME" \
    ${HYBRID_LAYOUT:+--hybrid-layout "$HYBRID_LAYOUT"}

echo
echo "=== Training complete! ==="
echo "Model tag: $RUN_NAME"
echo "Checkpoints in: ~/.cache/nanochat/checkpoints/$RUN_NAME/"

# Run CORE eval on the final checkpoint
FINAL_CKPT=$(ls -t ~/.cache/nanochat/checkpoints/$RUN_NAME/checkpoint_*.pt 2>/dev/null | head -1)
if [ -n "$FINAL_CKPT" ]; then
    echo
    echo "=== Running CORE evaluation ==="
    python3 -m scripts.base_eval \
        --model-tag="$RUN_NAME" \
        --device-batch-size=16 \
        --max-per-task=500 \
        --split-tokens=524288
fi

echo
echo "=== Done! ==="
