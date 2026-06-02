# Ternary LLM Quick Reference

## Core Concepts

### Ternary Quantization
```python
# Weights can only be: -1, 0, +1
scale = weight.abs().mean()
quantized = round(weight / scale)  # {-1, 0, +1}
dequantized = quantized * scale
```

### Straight-Through Estimator (STE)
```python
# Forward: use quantized
# Backward: gradient flows to original
ste_weight = weight + (quantized - weight).detach()
```

### BitLinear Layer
```python
class BitLinear(nn.Module):
    def forward(self, x):
        x_norm = RMSNorm(x)
        x_q = x_norm + (quantize_act(x_norm) - x_norm).detach()
        w_q = weight + (quantize_w(weight) - weight).detach()
        return F.linear(x_q, w_q)
```

## Key Differences from Standard Transformers

| Component | Standard | BitNet |
|-----------|----------|--------|
| Weights | FP32/FP16 | Ternary {-1,0,+1} |
| Activations | FP32/FP16 | INT8 |
| Linear Layer | nn.Linear | BitLinear |
| LayerNorm | LayerNorm | SubLayerNorm |
| Activation | GeLU/SiLU | ReLU² |
| Bias | Yes | **No** |
| Attention | MHA | GQA |

## BitNet Architecture

```
Input → Embedding (FP16)
     ↓
     BitBlock × N:
       ├─ SubLayerNorm
       ├─ BitAttention (BitLinear)
       ├─ SubLayerNorm
       └─ BitFFN (BitLinear + ReLU²)
     ↓
     SubLayerNorm
     ↓
     BitLinear (LM Head)
     ↓
Output Logits
```

## Quantization Functions

### Weight Quantization (Ternary)
```python
def quantize_weight(w):
    scale = w.abs().mean().clamp(min=1e-5)
    return torch.clamp(torch.round(w / scale), -1, 1) * scale
```

### Activation Quantization (INT8)
```python
def quantize_activation(x):
    scale = 127.0 / x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    return torch.clamp(torch.round(x * scale), -128, 127) / scale
```

## Training Configuration

```python
# Hyperparameters
learning_rate = 3e-4      # Higher than FP32!
warmup_steps = 2000
batch_size = 32
accumulation_steps = 4

# Precision
base_dtype = torch.bfloat16
weight_quantization = "ternary"
activation_quantization = "int8"

# Optimizer
optimizer = AdamW(lr=3e-4, weight_decay=0.01)
scheduler = CosineAnnealingLR(warmup=2000)
```

## Memory Savings

```
FP32:    32 bits/weight
FP16:    16 bits/weight
INT8:     8 bits/weight
Ternary:  1.58 bits/weight (log₂(3))

Example (50M params):
  FP32:    200 MB
  FP16:    100 MB
  INT8:     50 MB
  Ternary:  10 MB (20x savings!)
```

## Weight Distribution

After training, expect:
```
-1: ~40%
 0: ~20%
+1: ~40%
```

## Loss Curve Shape

```
Loss
10 |\
   | \
   |  \______
   |        \_____  (S-curve)
 3 |______________\___
   0    50k   100k  150k Steps
```

## Common Issues & Solutions

### Issue: Loss not decreasing
**Solution**: Increase learning rate (use 3e-4, not 1e-4)

### Issue: Exploding gradients
**Solution**: Use gradient clipping (max_norm=1.0)

### Issue: Weights not ternary
**Solution**: Train longer, check weight distribution

### Issue: Accuracy too low
**Solution**: Use distillation from FP32 teacher

## Debugging Commands

```python
# Check weight distribution
w = model.layers[0].attn.q_proj.weight
w_q = torch.clamp(torch.round(w / w.abs().mean()), -1, 1)
unique, counts = torch.unique(w_q, return_counts=True)
print(dict(zip(unique.tolist(), counts.tolist())))

# Check memory usage
print(f"Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# Check gradient flow
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: grad_norm={param.grad.norm():.4f}")
```

## Key Papers

1. **BitNet (Oct 2023)**: First 1-bit transformer
2. **BitNet b1.58 (Feb 2024)**: Ternary quantization
3. **BitNet 2B4T (Apr 2025)**: 2B parameter model

## Implementation Checklist

- [ ] Quantize weights to {-1, 0, +1}
- [ ] Quantize activations to INT8
- [ ] Use STE for gradient flow
- [ ] Remove all bias terms
- [ ] Use SubLayerNorm (mean subtraction)
- [ ] Use ReLU² activation
- [ ] Use GQA for efficiency
- [ ] Use RoPE for position encoding
- [ ] Higher learning rate (3e-4)
- [ ] Longer warmup (2000 steps)

## Quick Start

```bash
# Train BitNet
cd 02_bitnet_ternary
python train_bitnet_ternary.py

# Monitor training
watch -n 1 nvidia-smi

# Check loss curve
ls outputs_bitnet_ternary_*/loss_curve_live.png
```

## Performance Expectations

```
Training Time:  ~2-3 hours (50M params)
Memory Usage:   ~2 GB VRAM
Final Loss:     ~3.0-3.5 (vs 3.1 for FP8)
Speedup:        ~2-3x vs FP32
```

---

**Need more detail?** See `TERNARY_LLM_TUTORIAL.md` for complete guide.