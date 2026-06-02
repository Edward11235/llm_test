# Nanochat Training Setup for RTX 5080

## Current Status

Setup is running in background (PID: 447158)
- `uv sync --extra gpu` is installing dependencies
- This takes ~5-10 minutes depending on network speed

## Model Parameter Sizes

| Depth | Params | Model Dim | Heads | Training Time (RTX 5080) | VRAM Usage |
|-------|--------|-----------|-------|--------------------------|------------|
| d4    | 36.7M  | 256       | 2     | ~2 minutes               | ~4GB       |
| d6    | 73.5M  | 384       | 3     | ~3 minutes               | ~6GB       |
| d8    | 125.8M | 512       | 4     | ~5 minutes               | ~8GB       |
| d10   | 196.0M | 640       | 5     | ~8 minutes               | ~10GB      |
| d12   | 286.3M | 768       | 6     | ~12 minutes              | ~12GB      |
| d24   | 1.38B  | 1536      | 12    | ~2 hours (8xH100)        | Won't fit  |

## Recommended Configuration for RTX 5080 (16GB)

**Quick test (5 min):** d8 with batch_size=16
**Moderate test (10 min):** d10 with batch_size=12
**Longer test (15 min):** d12 with batch_size=8

## Key Differences from Our BF16 Training

### 1. **Muon Optimizer** (Instead of AdamW)
- Uses orthogonalization for faster convergence
- Separate learning rates for different parameter types
- Embeddings: LR=0.3, Matrices: LR=0.02, Scalars: LR=0.5

### 2. **Modern Architecture**
- Rotary embeddings (no positional embeddings)
- QK normalization for stability
- ReLU² activation (faster than GELU)
- No biases in linear layers
- Group-Query Attention (GQA)

### 3. **Compute-Optimal Scaling**
- Single `--depth` dial auto-calculates all hyperparameters
- Follows Chinchilla scaling laws
- Optimal data:param ratio

### 4. **FP8 Training** (Optional)
- ~150 lines implementation (vs torchao's ~2000)
- Uses `torch._scaled_mm` directly
- E4M3 for activations, E5M2 for gradients

### 5. **Flash Attention 3**
- Auto-detects hardware (Hopper+)
- Falls back to SDPA on RTX 5080
- Sliding window attention patterns

## Training Commands

### After setup completes:

```bash
# Quick test (d8, ~5 min)
cd /home/edward/Desktop/ternary_liquid_LLM_research/03_reference_implementations/nanochat
source .venv/bin/activate
bash train_rtx5080.sh --depth=8

# Or manually:
python -m scripts.base_train \
    --depth=8 \
    --run="d8_test" \
    --device-batch-size=16 \
    --num-iterations=5000 \
    --eval-every=500 \
    --sample-every=1000
```

### For longer training:

```bash
# d10 (196M params, ~10 min)
python -m scripts.base_train \
    --depth=10 \
    --device-batch-size=12 \
    --num-iterations=10000

# d12 (286M params, GPT-1 size, ~15 min)
python -m scripts.base_train \
    --depth=12 \
    --device-batch-size=8 \
    --num-iterations=15000
```

## What to Monitor During Training

1. **Validation BPB** (Bits Per Byte) - vocab-size-invariant loss metric
2. **Training throughput** - tokens/second
3. **MFU** (Model FLOPS Utilization) - should be ~40-50% on RTX 5080
4. **VRAM usage** - should stay under 16GB
5. **Sample generation** - check quality every 1000 steps

## Expected Results

### d8 (125M params) after 5000 steps:
- Val BPB: ~1.5-2.0
- Can generate simple text
- Training time: ~5 minutes

### d10 (196M params) after 10000 steps:
- Val BPB: ~1.2-1.5
- Better text quality
- Training time: ~10 minutes

### d12 (286M params) after 15000 steps:
- Val BPB: ~1.0-1.2
- GPT-1 level capability
- Training time: ~15 minutes

## Next Steps

1. Wait for setup to complete (~5-10 min)
2. Run quick test: `bash train_rtx5080.sh --depth=8`
3. Monitor training in console
4. Chat with model: `python -m scripts.chat_cli -p "Hello"`
5. Compare results with our BF16 training

## Files Created

- `/home/edward/Desktop/ternary_liquid_LLM_research/03_reference_implementations/nanochat/setup_rtx5080.sh`
- `/home/edward/Desktop/ternary_liquid_LLM_research/03_reference_implementations/nanochat/train_rtx5080.sh`
- `/home/edward/Desktop/ternary_liquid_LLM_research/03_reference_implementations/nanochat/calculate_params.py`

## Setup Progress

Check progress:
```bash
# Check if packages are installed
ls /home/edward/Desktop/ternary_liquid_LLM_research/03_reference_implementations/nanochat/.venv/lib/python*/site-packages/

# Check if data is downloaded
ls ~/.cache/nanochat/data/

# Check process status
ps aux | grep uv
```