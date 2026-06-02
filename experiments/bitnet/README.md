# BitNet b1.58 - Pure Ternary Implementation

True ternary weights {-1, 0, +1} for ultra-low-precision LLM training.

## What is BitNet b1.58?

BitNet b1.58 is a 1.58-bit LLM architecture where weights are quantized to three values:
- **-1**: Negative weight
- **0**: Zero weight (no connection)
- **+1**: Positive weight

This achieves:
- **~8x memory savings** vs FP32
- **~4x memory savings** vs FP8
- **~2-3x training speedup** (expected)
- **Minimal accuracy loss** with proper quantization

## Key Concepts

### Ternary Quantization

Weights are quantized using **absmean scaling**:

```python
scale = 1.0 / abs(weight).mean()
quantized = round(weight * scale)  # {-1, 0, +1}
dequantized = quantized / scale
```

### Straight-Through Estimator (STE)

During training, gradients flow through quantization:

```python
# Forward: use quantized weights
w_quant = weight + (quantize(weight) - weight).detach()

# Backward: gradients flow to original weight
# .detach() breaks the graph for forward, but gradients still flow
```

### 8-bit Activations

Activations are quantized per-token:

```python
scale = 127.0 / abs(x).max()
quantized = round(x * scale)  # [-128, 127]
dequantized = quantized / scale
```

## Files

```
02_bitnet_ternary/
├── train_bitnet_ternary.py    # Pure ternary training ⭐
├── train_bitnet.py            # W2A8 training
└── src/
    ├── bitnet_pure_ternary.py # True {-1,0,+1} implementation
    ├── bitnet_training.py     # W2A8 implementation
    ├── model.py               # Original ternary model
    ├── config.py              # Configuration
    └── dataset.py             # Data loading
```

## Implementations

### 1. Pure Ternary {-1, 0, +1} (Recommended)

```bash
python train_bitnet_ternary.py
```

**Features**:
- True ternary weights (1.58 bits)
- 8-bit activations
- SubLayerNorm (mean subtraction)
- ReLU² activation
- GQA (Grouped Query Attention)
- No bias terms
- RoPE (Rotary Position Embeddings)

**Expected time**: ~2-3 hours

### 2. W2A8 (2-bit weights, 8-bit activations)

```bash
python train_bitnet.py
```

**Features**:
- 2-bit weights (5 values: -2, -1, 0, +1, +2)
- 8-bit activations
- Similar to Microsoft's implementation

**Expected time**: ~2-3 hours

## Architecture Details

### BitLinear Layer

```python
class BitLinear(nn.Module):
    def forward(self, x):
        # 1. Normalize input
        x_norm = RMSNorm(x)
        
        # 2. Quantize activation (8-bit)
        x_quant = x_norm + (activation_quant(x_norm) - x_norm).detach()
        
        # 3. Quantize weights (ternary)
        w_quant = weight + (weight_quant(weight) - weight).detach()
        
        # 4. Linear transformation
        return F.linear(x_quant, w_quant)
```

### SubLayerNorm

```python
class SubLayerNorm(nn.Module):
    """Mean subtraction only, learnable gamma"""
    def forward(self, x):
        return (x - x.mean(-1, keepdim=True)) * gamma
```

### ReLU² Activation

```python
class ReLUSq(nn.Module):
    """Squared ReLU (from BitNet paper)"""
    def forward(self, x):
        return relu(x) ** 2
```

### Grouped Query Attention (GQA)

```python
# 8 query heads, 2 KV heads
# Each KV head serves 4 query heads
# Reduces memory by 4x
n_head = 8
n_kv_head = 2
```

## Model Configuration

```python
# 50M Parameters
vocab_size = 50257
d_model = 512
n_layer = 8
n_head = 8
n_kv_head = 2  # GQA
ffn_dim = 1365  # 512 * 8/3
block_size = 2048

# No bias terms anywhere
```

## Training Configuration

```python
batch_size = 32
accumulation_steps = 4
learning_rate = 3e-4
warmup_steps = 2000
max_steps = 152,588

# Precision
base_dtype = torch.bfloat16
weight_quantization = "ternary"  # {-1, 0, +1}
activation_quantization = "int8"  # [-128, 127]
```

## Quantization Math

### Weight Quantization

```
Original weight: [0.5, -0.3, 0.1, -0.8, 0.6]
Scale: 1.0 / mean(abs([0.5, 0.3, 0.1, 0.8, 0.6])) = 1.0 / 0.46 = 2.17

Scaled: [1.09, -0.65, 0.22, -1.74, 1.30]
Rounded: [1, -1, 0, -2, 1]  # Clamped to {-1, 0, +1} for pure ternary
Clamped: [1, -1, 0, -1, 1]

Dequantized: [0.46, -0.46, 0, -0.46, 0.46]
```

### Activation Quantization

```
Original: [2.5, -1.3, 0.8, -3.2]
Scale: 127.0 / 3.2 = 39.69

Scaled: [99.2, -51.6, 31.8, -127.0]
Rounded: [99, -52, 32, -127]

Dequantized: [2.49, -1.31, 0.80, -3.20]
```

## Comparison with FP8

| Feature | FP8 | BitNet Ternary |
|---------|-----|----------------|
| Weight bits | 8 | 1.58 (ternary) |
| Activation bits | 8 | 8 |
| Memory (weights) | 1x | **0.2x** |
| Compute | Matmul | Add/Sub (potential) |
| Hardware support | Tensor cores | Custom kernels needed |
| Training speed | 4.5h | ~2-3h (expected) |

## Why Ternary is Faster

1. **Memory bandwidth**: 8x less data to move
2. **Cache efficiency**: Smaller weights fit better in L2 cache
3. **Potential for addition-only**: 
   - Multiplication by {-1, 0, +1} = addition/subtraction
   - `x * 1 = x`, `x * -1 = -x`, `x * 0 = 0`
   - **But**: Current GPUs don't have dedicated ternary hardware

## Current Implementation

**Note**: We still use multiplication because:
- GPUs have optimized matmul units (tensor cores)
- No dedicated ternary hardware exists
- STE requires gradients to flow through quantization

**Future**: Custom CUDA kernels could implement addition-only matmul for true ternary speedup.

## Reference Implementations

See `03_reference_implementations/` for:

1. **Microsoft BitNet**: Official inference kernels (W2A8)
2. **bitnet_reversed_1**: Clean PyTorch implementation
3. **bitnet_reversed_2**: Another reverse-engineered version

## Key Differences from Microsoft

| Feature | Microsoft | Our Pure Ternary |
|---------|-----------|------------------|
| Weight values | {-2, -1, 0, +1, +2} | {-1, 0, +1} |
| Weight bits | 2-bit (5 values) | 1.58-bit (3 values) |
| CUDA kernels | Optimized inference | Training only (PyTorch) |
| dp4a instruction | Yes | No (pure PyTorch) |

## Training Tips

1. **Use BF16 base**: Quantization happens on BF16 weights
2. **Warmup is critical**: Ternary models need gradual quantization
3. **Monitor weight distribution**: Should cluster around {-1, 0, +1}
4. **Loss curve**: S-shaped, different from FP training
5. **Gradient clipping**: Use max_norm=1.0

## Expected Results

### Loss Convergence

- **Start**: ~10.8 (same as FP8/BF16)
- **Mid-training**: Rapid drop (quantization kicks in)
- **Final**: ~3.0-3.5 (slightly higher than FP8)

### Weight Distribution

After training, weights should be:
- **~40%**: -1
- **~20%**: 0
- **~40%**: +1

### Memory Usage

```
FP32: 200MB (50M params × 4 bytes)
BF16: 100MB (50M params × 2 bytes)
FP8:  50MB  (50M params × 1 byte)
Ternary: ~25MB (50M params × 1.58 bits ≈ 0.2 bytes)
```

## Next Steps

1. ✅ Implementation complete
2. ⏳ Training in progress
3. 📋 Compare with FP8 results
4. 📋 Implement custom CUDA kernels
5. 📋 Scale to larger models

## References

- [BitNet Paper](https://arxiv.org/abs/2402.17764)
- [BitNet b1.58 2B4T](https://arxiv.org/abs/2504.12285)
- [Microsoft BitNet GitHub](https://github.com/microsoft/BitNet)
- [Training Tips PDF](https://github.com/microsoft/unilm/blob/master/bitnet/The-Era-of-1-bit-LLMs__Training_Tips_Code_FAQ.pdf)

## Questions?

- **Why ternary?**: Memory efficiency + potential for addition-only compute
- **Why STE?**: Gradients must flow through non-differentiable quantization
- **Why ReLU²?**: Better performance with quantized weights
- **Why no bias?**: Quantization is regularization, bias adds complexity