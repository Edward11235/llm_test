#!/bin/bash
# Train nanochat on RTX 5080 (16GB VRAM)
# Usage: bash train_rtx5080.sh --depth=8

set -e

NANOCHAT_DIR="/home/edward/Desktop/ternary_liquid_LLM_research/03_reference_implementations/nanochat"
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
export OMP_NUM_THREADS=1

# Default depth
DEPTH=${1:-8}

echo "========================================"
echo "Training Nanochat on RTX 5080"
echo "========================================"
echo "Depth: $DEPTH"
echo ""

cd $NANOCHAT_DIR

# Activate venv
source .venv/bin/activate

# Check if tokenizer exists, train if not
if [ ! -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.model" ]; then
    echo "[1/3] Training tokenizer..."
    python -m scripts.tok_train
    python -m scripts.tok_eval
else
    echo "[1/3] ✓ Tokenizer already exists"
fi

# Download more data shards if needed (for longer training)
echo ""
echo "[2/3] Checking dataset..."
if [ ! -f "$NANOCHAT_BASE_DIR/data/shard_008.bin" ]; then
    echo "Downloading additional shards..."
    python -m nanochat.dataset -n 20
else
    echo "✓ Dataset ready"
fi

# Start training
echo ""
echo "[3/3] Starting training..."
echo ""

# Calculate optimal batch size for 16GB VRAM
# For d8 (125M params): device_batch_size=16 works
# For d10 (196M params): device_batch_size=12 works
# For d12 (286M params): device_batch_size=8 works

if [ $DEPTH -le 8 ]; then
    DEVICE_BATCH=16
elif [ $DEPTH -le 10 ]; then
    DEVICE_BATCH=12
elif [ $DEPTH -le 12 ]; then
    DEVICE_BATCH=8
else
    DEVICE_BATCH=4
fi

echo "Configuration:"
echo "  - Depth: $DEPTH"
echo "  - Device batch size: $DEVICE_BATCH"
echo "  - Training for 5000 steps (quick test)"
echo ""

# Run training (single GPU, no torchrun)
python -m scripts.base_train \
    --depth=$DEPTH \
    --run="d${DEPTH}_rtx5080" \
    --device-batch-size=$DEVICE_BATCH \
    --num-iterations=5000 \
    --eval-every=500 \
    --sample-every=1000 \
    --save-every=1000 \
    --core-metric-every=-1 \
    --device-type=cuda

echo ""
echo "========================================"
echo "Training Complete!"
echo "========================================"
echo ""
echo "Checkpoint saved to: $NANOCHAT_BASE_DIR/base_checkpoints/d${DEPTH}/"
echo ""
echo "To chat with your model:"
echo "  python -m scripts.chat_cli -p 'Hello, how are you?'"
echo ""
echo "To continue training:"
echo "  python -m scripts.base_train --depth=$DEPTH --resume-from-step=5000 ..."
echo ""