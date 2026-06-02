#!/bin/bash
# Monitor nanochat training progress

echo "========================================"
echo "Nanochat Training Monitor"
echo "========================================"
echo ""

# Check if training is running
if pgrep -f "base_train" > /dev/null; then
    echo "✓ Training is RUNNING"
    echo ""

    # Show GPU status
    echo "GPU Status:"
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits | awk -F', ' '{printf "  GPU Util: %s%% | VRAM: %s/%s MB | Temp: %s°C\n", $1, $2, $3, $4}'

    echo ""

    # Show process info
    echo "Process Info:"
    ps aux | grep "base_train" | grep -v grep | awk '{printf "  PID: %s | CPU: %s%% | MEM: %s%%\n", $2, $3, $4}'

    echo ""

    # Check for checkpoints
    CHECKPOINT_DIR="$HOME/.cache/nanochat/base_checkpoints/d12"
    if [ -d "$CHECKPOINT_DIR" ]; then
        echo "Checkpoints:"
        ls -lht "$CHECKPOINT_DIR" | head -5 | awk '{if (NR>1) printf "  %s  %s\n", $9, $6" "$7" "$8}'
    fi

    echo ""

    # Estimate time remaining
    echo "Training Progress:"
    echo "  Model: d12 (286M params)"
    echo "  Target: 15,000 iterations"
    echo "  Estimated time: ~15-20 minutes total"
    echo ""
    echo "Monitor with: watch -n 5 bash $0"

else
    echo "✗ Training is NOT running"
    echo ""
    echo "To start training:"
    echo "  cd /home/edward/Desktop/ternary_liquid_LLM_research/03_reference_implementations/nanochat"
    echo "  source .venv/bin/activate"
    echo "  python -m scripts.base_train --depth=12 --device-batch-size=8 --num-iterations=15000 --run=dummy"
fi

echo ""
echo "========================================"
