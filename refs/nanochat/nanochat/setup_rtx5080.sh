#!/bin/bash
# Setup and train nanochat on RTX 5080 (16GB VRAM)
# This script sets up everything needed to train nanochat

set -e  # Exit on error

NANOCHAT_DIR="/home/edward/Desktop/ternary_liquid_LLM_research/03_reference_implementations/nanochat"
VENV_DIR="$NANOCHAT_DIR/.venv"

echo "========================================"
echo "Nanochat Setup for RTX 5080 (16GB)"
echo "========================================"

# Step 1: Install uv if not present
echo ""
echo "[1/6] Checking uv installation..."
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
else
    echo "✓ uv already installed"
fi

# Step 2: Create virtual environment
echo ""
echo "[2/6] Setting up virtual environment..."
cd $NANOCHAT_DIR
if [ ! -d ".venv" ]; then
    echo "Creating venv..."
    uv venv
else
    echo "✓ venv already exists"
fi

# Step 3: Install dependencies
echo ""
echo "[3/6] Installing dependencies (this may take a few minutes)..."
uv sync --extra gpu

# Step 4: Activate venv
echo ""
echo "[4/6] Activating virtual environment..."
source .venv/bin/activate

# Step 5: Verify installation
echo ""
echo "[5/6] Verifying installation..."
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

# Step 6: Download initial data
echo ""
echo "[6/6] Downloading initial dataset (8 shards, ~800MB)..."
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR
python -m nanochat.dataset -n 8

echo ""
echo "========================================"
echo "✓ Setup Complete!"
echo "========================================"
echo ""
echo "Model sizes available:"
echo "  - d4:  36.7M params  (very fast, good for testing)"
echo "  - d6:  73.5M params  (fast)"
echo "  - d8:  125.8M params (moderate)"
echo "  - d10: 196.0M params (moderate)"
echo "  - d12: 286.3M params (GPT-1 size, ~5 min on RTX 5080)"
echo ""
echo "For RTX 5080 (16GB), recommended: d8 or d10"
echo ""
echo "To start training, run:"
echo "  bash $NANOCHAT_DIR/train_rtx5080.sh --depth=8"
echo ""
