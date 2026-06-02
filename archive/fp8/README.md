# FP8 Training Experiments

Training GPT-2 style models with FP8 precision using NVIDIA Transformer Engine on RTX 5080.

## What is FP8?

FP8 (8-bit Floating Point) is a precision format supported by NVIDIA Hopper, Ada, and Blackwell GPUs. It offers:
- **2x memory savings** vs BF16
- **1.5-2x speedup** in training
- **Minimal accuracy loss** with proper scaling

### FP8 Formats

- **E4M3**: 4-bit exponent, 3-bit mantissa (forward pass)
- **E5M2**: 5-bit exponent, 2-bit mantissa (backward pass)
- **HYBRID**: Uses E4M3 for activations, E5M2 for gradients

## Files

```
01_fp8_training/
├── train_fp8_optimized.py    # Optimized FP8 training (4.5h) ⭐
├── train_fp8.py              # Basic FP8 training (6h)
├── train_bf16.py             # BF16 baseline (8h)
├── chat.py                   # Interactive chat with trained model
└── src/
    ├── model_te.py           # GPT-2 with Transformer Engine layers
    ├── model_bf16.py         # Standard GPT-2 in BF16
    └── config.py             # Model configuration
```

## Training Results

| Script | Time | Final Loss | Speedup | Notes |
|--------|------|------------|---------|-------|
| train_bf16.py | 8h 2m | 3.1354 | 1.0x | Baseline |
| train_fp8.py | 6h | ~3.1 | 1.33x | FP8 HYBRID |
| train_fp8_optimized.py | 4h 30m | ~3.1 | **1.78x** | FP8 + optimizations |

## Quick Start

### 1. Train BF16 Model (Baseline)

```bash
python train_bf16.py
```

- **Time**: ~8 hours
- **Output**: `outputs_fresh_<timestamp>/`
- **Checkpoint**: Every 5000 steps
- **Loss curve**: `loss_curve_live.png`

### 2. Train FP8 Model

```bash
python train_fp8.py
```

- **Time**: ~6 hours
- **Requires**: Transformer Engine built from source
- **Format**: FP8 HYBRID (E4M3 forward, E5M2 backward)

### 3. Train FP8 Optimized (Recommended)

```bash
python train_fp8_optimized.py
```

- **Time**: ~4.5 hours
- **Optimizations**:
  - Batch size: 32 (doubled)
  - Workers: 16 (doubled)
  - torch.compile enabled
  - Persistent workers
  - Fused AdamW

### 4. Chat with Trained Model

```bash
python chat.py
```

Interactive chat interface using the trained model.

## Transformer Engine Setup

### Requirements

- CUDA 12.1+ (we use 13.2)
- cuDNN 9.3+
- PyTorch 2.1+

### Build from Source (Required for RTX 5080)

```bash
cd ../50M_parameter_LLM_training/TransformerEngine
export CUDACXX=/usr/local/cuda-13.2/bin/nvcc
export NVTE_CUDA_ARCHS="120a"
export NVTE_FRAMEWORK=pytorch
MAX_JOBS=2 pip install --no-build-isolation .
```

### Verify Installation

```bash
python -c "import transformer_engine.pytorch as te; print('TE OK')"
```

## Model Architecture

```python
Config:
  n_embd = 512        # Embedding dimension
  n_layer = 8         # Number of transformer layers
  n_head = 8          # Number of attention heads
  vocab_size = 50257  # GPT-2 tokenizer
  n_positions = 512   # Max sequence length
  
Parameters: ~50M
```

## Training Configuration

```python
# Optimized FP8 settings
batch_size = 32
accumulation_steps = 4
effective_batch = 128

learning_rate = 1e-3
warmup_steps = 2000
max_steps = 152,588

scheduler = "cosine"
min_lr = 1e-4
weight_decay = 0.01

# FP8 recipe
fp8_format = Format.HYBRID  # E4M3 + E5M2
margin = 0
interval = 1
```

## Key Optimizations

### 1. Batch Size

- **Before**: 16 × 8 accumulation = 128
- **After**: 32 × 4 accumulation = 128
- **Benefit**: Better GPU utilization, fewer gradient updates

### 2. torch.compile

```python
model = torch.compile(model, mode="default", dynamic=True)
```

- **Speedup**: 10-15%
- **Note**: Use `mode="default"` with FP8 (not `reduce-overhead`)

### 3. Data Loading

```python
DataLoader(
    batch_size=32,
    num_workers=16,        # Doubled
    pin_memory=True,
    prefetch_factor=4,
    persistent_workers=True  # Keep workers alive
)
```

### 4. Optimizer

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=0.01,
    fused=True  # Fused CUDA kernels
)
```

## Troubleshooting

### Issue: "Could not find shared object file"

**Solution**: Transformer Engine PyTorch extension not built

```bash
# Rebuild with PyTorch framework
export NVTE_FRAMEWORK=pytorch
pip install --no-build-isolation .
```

### Issue: "cudnn.h not found"

**Solution**: Install cuDNN

```bash
sudo apt install cudnn9-cuda-13
```

### Issue: "FP4 cvt PTX instructions are architecture-specific"

**Solution**: RTX 5080 (sm_120a) not supported for NVFP4 in TE 2.15. Use FP8 instead.

### Issue: CUDA graphs error with torch.compile

**Solution**: Use `mode="default"` instead of `mode="reduce-overhead"`

```python
# Wrong
model = torch.compile(model, mode="reduce-overhead")

# Correct
model = torch.compile(model, mode="default", dynamic=True)
```

## Performance Tips

1. **Monitor GPU utilization**: `watch -n 1 nvidia-smi`
2. **Check VRAM**: FP8 uses ~50% less memory than BF16
3. **Increase batch size**: If VRAM allows, try 48 or 64
4. **Use fused optimizer**: `fused=True` in AdamW
5. **Enable persistent workers**: Avoid worker restart overhead

## Checkpoints

Models are saved every 5000 steps:

```
outputs_fp8_optimized_<timestamp>/
├── checkpoint_step_5000.pt
├── checkpoint_step_10000.pt
├── ...
├── final_model_fp8_optimized.pt
├── loss_curve_live.png
└── loss_history.json
```

### Resume Training

```bash
python train_fp8_optimized.py --resume
```

## Loss Curves

- **BF16**: Starts at 10.8, converges to 3.1354
- **FP8**: Similar convergence, slightly faster
- **Shape**: S-curve typical of LLM training

## Next Steps

1. ✅ BF16 training complete
2. ✅ FP8 training complete
3. ⏳ BitNet ternary training (in progress)
4. 📋 Compare all three approaches
5. 📋 Evaluate generation quality

## References

- [Transformer Engine Documentation](https://docs.nvidia.com/deeplearning/transformer-engine/)
- [FP8 Formats Paper](https://arxiv.org/abs/2209.05433)
- [NVIDIA FP8 Training Guide](https://developer.nvidia.com/blog/fp8-precision-training/)
