# Complete Guide to Ternary LLMs (BitNet b1.58)

**A comprehensive tutorial for understanding and implementing ternary neural networks**

*Prerequisites: Basic understanding of attention mechanisms and deep learning*

---

## Table of Contents

1. [Introduction: Why Ternary?](#1-introduction-why-ternary)
2. [Fundamentals of Quantization](#2-fundamentals-of-quantization)
3. [Ternary Quantization Deep Dive](#3-ternary-quantization-deep-dive)
4. [The Straight-Through Estimator (STE)](#4-the-straight-through-estimator-ste)
5. [BitNet Architecture](#5-bitnet-architecture)
6. [Implementation Step-by-Step](#6-implementation-step-by-step)
7. [Training Dynamics](#7-training-dynamics)
8. [Practical Considerations](#8-practical-considerations)
9. [Advanced Topics](#9-advanced-topics)
10. [Hands-On Exercises](#10-hands-on-exercises)

---

## 1. Introduction: Why Ternary?

### 1.1 The Memory Problem in LLMs

Large Language Models have a fundamental problem: **they're huge**.

```
GPT-3 (175B parameters):
- FP32: 700 GB memory
- FP16: 350 GB memory
- INT8: 175 GB memory
```

Even with quantization, deploying these models is expensive. What if we could reduce weights to just **3 values**?

### 1.2 What is Ternary?

**Ternary** means "three values". In neural networks, this means weights can only be:

```
-1  (negative connection)
 0  (no connection)
+1  (positive connection)
```

This is **1.58 bits** per weight (log₂(3) ≈ 1.585).

### 1.3 Why Not Binary?

Binary networks use only {-1, +1} (1 bit). But they have a problem:

```
Binary:   [-1, +1, -1, +1]  →  All weights are "active"
Ternary:  [-1,  0, +1,  0]  →  Some weights are "off"
```

The **zero** in ternary acts like a built-in pruning mechanism, making the network sparse and more expressive.

### 1.4 Memory Savings

```
Standard FP32:    32 bits per weight
FP16:             16 bits per weight
INT8:              8 bits per weight
Ternary:       ~1.58 bits per weight

Savings: 32 / 1.58 = 20x smaller than FP32!
```

---

## 2. Fundamentals of Quantization

### 2.1 What is Quantization?

Quantization maps continuous values to discrete values. Think of it like rounding:

```python
# Continuous
weight = 0.723

# Quantized to integers
quantized = round(weight)  # 1

# Quantized to ternary
quantized = round(weight)  # 1 (if we allow -1, 0, 1)
```

### 2.2 Types of Quantization

#### Post-Training Quantization (PTQ)
```
1. Train model in FP32
2. Quantize weights after training
3. Deploy quantized model
```

**Problem**: Accuracy loss after quantization

#### Quantization-Aware Training (QAT)
```
1. Simulate quantization during training
2. Model learns to handle quantization
3. Deploy with minimal accuracy loss
```

**BitNet uses QAT** - this is what we'll learn.

### 2.3 Quantization Parameters

Every quantization scheme needs:

1. **Scale**: Maps real values to quantized range
2. **Zero-point**: Offset for asymmetric quantization
3. **Bit-width**: Number of bits (8, 4, 2, or 1.58)

---

## 3. Ternary Quantization Deep Dive

### 3.1 The BitNet Quantization Function

BitNet uses **absmean quantization** for weights:

```python
def quantize_weight_ternary(weight):
    """
    Quantize weight matrix to {-1, 0, +1}
    
    Steps:
    1. Compute scale = mean(|weight|)
    2. Scale weights
    3. Round to nearest integer
    4. Clamp to {-1, 0, +1}
    5. Dequantize for computation
    """
    # Step 1: Compute scale
    scale = weight.abs().mean()
    
    # Step 2: Scale weights
    scaled = weight / scale
    
    # Step 3: Round
    rounded = torch.round(scaled)
    
    # Step 4: Clamp to ternary
    clamped = torch.clamp(rounded, -1, 1)
    
    # Step 5: Dequantize
    dequantized = clamped * scale
    
    return dequantized
```

### 3.2 Why Absmean Scaling?

**Problem**: Different layers have different weight magnitudes

```python
Layer 1 weights: [0.001, 0.002, -0.001]  # Very small
Layer 2 weights: [10.5, -8.3, 5.2]       # Very large
```

**Solution**: Scale by mean absolute value

```python
Layer 1: scale = 0.0013 → [0.77, 1.54, -0.77] → [1, 2, -1] → clamp to [1, 1, -1]
Layer 2: scale = 8.0    → [1.31, -1.04, 0.65] → [1, -1, 1]
```

Now both layers use the same quantization range!

### 3.3 Activation Quantization

BitNet quantizes activations to 8-bit:

```python
def quantize_activation_int8(activation):
    """
    Per-token quantization to [-128, 127]
    
    Why per-token? Each token has different activation magnitude
    """
    # Find max absolute value per token
    max_val = activation.abs().max(dim=-1, keepdim=True)
    
    # Compute scale (127 for signed 8-bit)
    scale = 127.0 / max_val
    
    # Quantize
    quantized = torch.round(activation * scale)
    quantized = torch.clamp(quantized, -128, 127)
    
    # Dequantize
    dequantized = quantized / scale
    
    return dequantized
```

### 3.4 Why 8-bit Activations?

```
Weights: Ternary (1.58 bits) → Very low precision
Activations: 8-bit → Higher precision

Why not ternary activations?
- Activations change every forward pass
- Need higher precision to represent gradients
- 8-bit is a good balance
```

---

## 4. The Straight-Through Estimator (STE)

### 4.1 The Problem with Quantization

Quantization is **non-differentiable**:

```python
weight = 0.7
quantized = round(weight)  # 1

# What's the gradient?
d(quantized) / d(weight) = ?
```

The `round()` function has derivative = 0 almost everywhere!

### 4.2 The STE Solution

**Idea**: Use quantized values in forward pass, but let gradients flow through as if nothing happened.

```python
# Forward pass
quantized = round(weight)
output = use_quantized(quantized)

# Backward pass (STE magic)
gradient_flows_to(weight)  # As if we never quantized!
```

### 4.3 Implementing STE in PyTorch

PyTorch makes this easy with `.detach()`:

```python
def ste_quantize(weight):
    """
    Straight-Through Estimator for quantization
    
    Forward: quantized value
    Backward: gradient flows to original weight
    """
    # Compute quantized value
    quantized = quantize(weight)
    
    # STE magic:
    # - Forward: use quantized
    # - Backward: gradient bypasses quantization
    ste_weight = weight + (quantized - weight).detach()
    
    return ste_weight
```

**How it works**:

```python
# Forward pass
weight = 0.7
quantized = 1.0
ste_weight = 0.7 + (1.0 - 0.7).detach()
           = 0.7 + 0.3  # .detach() removes 0.3 from graph
           = 1.0        # Forward uses quantized

# Backward pass
# Gradient flows to the first 0.7 (the original weight)
# The 0.3 is detached, so no gradient there
```

### 4.4 Visual Understanding

```
Forward Pass:
weight ──→ quantize ──→ quantized
  │                        │
  └──→ (+) ←── .detach() ←┘
       │
       └──→ output

Backward Pass:
gradient ──→ weight (✓ receives gradient)
         ↘ 
           quantized (✗ no gradient, detached)
```

### 4.5 Why Does STE Work?

Intuition: We're telling the network:

> "Use quantized weights during inference, but learn as if you're updating continuous weights"

The network learns to push weights toward values that quantize well.

---

## 5. BitNet Architecture

### 5.1 Overview

BitNet is based on LLaMA architecture with key modifications:

```
Standard Transformer:
- nn.Linear (FP32/FP16 weights)
- LayerNorm
- GeLU/SiLU activation
- Bias terms

BitNet Transformer:
- BitLinear (ternary weights)
- RMSNorm or SubLayerNorm
- ReLU² activation
- No bias terms
```

### 5.2 BitLinear Layer

This is the core innovation:

```python
class BitLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Store weights in FP16/BF16
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features) * 0.02
        )
        # NO bias (BitNet removes all biases)
        self.norm = RMSNorm(in_features)
    
    def forward(self, x):
        # 1. Normalize input
        x_norm = self.norm(x)
        
        # 2. Quantize activation (8-bit) with STE
        x_quant = x_norm + (
            quantize_activation(x_norm) - x_norm
        ).detach()
        
        # 3. Quantize weight (ternary) with STE
        w_quant = self.weight + (
            quantize_weight(self.weight) - self.weight
        ).detach()
        
        # 4. Linear transformation
        return F.linear(x_quant, w_quant)
```

### 5.3 Why No Bias?

BitNet removes all bias terms. Here's why:

1. **Quantization is regularization**
   - Limiting weights to {-1, 0, +1} already constrains the model
   - Bias adds another parameter to learn

2. **Simplicity**
   - Fewer parameters = faster training
   - Easier to implement quantization

3. **Empirical results**
   - Removing bias doesn't hurt performance
   - Actually improves generalization

### 5.4 SubLayerNorm vs LayerNorm

**LayerNorm**:
```python
output = (x - mean) / std * gamma + beta
```

**SubLayerNorm** (BitNet):
```python
output = (x - mean) * gamma  # No std normalization, no beta
```

Why? Simpler, works better with quantization.

### 5.5 ReLU² Activation

BitNet uses squared ReLU instead of GeLU:

```python
# Standard
output = GeLU(x)

# BitNet
output = ReLU(x) ** 2
```

**Why ReLU²?**

1. Simpler computation
2. Works better with quantized weights
3. Empirically better for ternary networks

---

## 6. Implementation Step-by-Step

Let's build BitNet from scratch!

### 6.1 Step 1: Quantization Functions

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def quantize_weight(w):
    """Quantize weights to ternary {-1, 0, +1}"""
    # Compute scale (absmean)
    scale = w.abs().mean().clamp(min=1e-5)
    
    # Scale, round, clamp
    w_scaled = w / scale
    w_quant = torch.round(w_scaled).clamp(-1, 1)
    
    # Dequantize
    return w_quant * scale


def quantize_activation(x):
    """Quantize activations to 8-bit"""
    # Per-token scale
    scale = 127.0 / x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    
    # Quantize
    x_quant = torch.round(x * scale).clamp(-128, 127)
    
    # Dequantize
    return x_quant / scale
```

### 6.2 Step 2: BitLinear Layer

```python
class BitLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Weights stored in BF16
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features) * 0.02
        )
        
        # RMSNorm for input
        self.norm = nn.RMSNorm(in_features)
    
    def forward(self, x):
        # Normalize
        x_norm = self.norm(x)
        
        # Quantize with STE
        x_q = x_norm + (quantize_activation(x_norm) - x_norm).detach()
        w_q = self.weight + (quantize_weight(self.weight) - self.weight).detach()
        
        # Linear
        return F.linear(x_q, w_q)
```

### 6.3 Step 3: Attention with BitLinear

```python
class BitAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        # Replace nn.Linear with BitLinear
        self.q_proj = BitLinear(embed_dim, embed_dim)
        self.k_proj = BitLinear(embed_dim, embed_dim)
        self.v_proj = BitLinear(embed_dim, embed_dim)
        self.o_proj = BitLinear(embed_dim, embed_dim)
    
    def forward(self, x):
        B, T, C = x.shape
        
        # Project Q, K, V
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim)
        
        # Attention (standard)
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        
        # Output projection
        out = out.reshape(B, T, C)
        return self.o_proj(out)
```

### 6.4 Step 4: Feed-Forward Network

```python
class BitFFN(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.fc1 = BitLinear(embed_dim, hidden_dim)
        self.fc2 = BitLinear(hidden_dim, embed_dim)
    
    def forward(self, x):
        # ReLU² activation
        x = self.fc1(x)
        x = F.relu(x) ** 2  # Squared ReLU
        x = self.fc2(x)
        return x
```

### 6.5 Step 5: Complete Transformer Block

```python
class BitBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, hidden_dim):
        super().__init__()
        self.ln1 = SubLayerNorm(embed_dim)
        self.attn = BitAttention(embed_dim, num_heads)
        self.ln2 = SubLayerNorm(embed_dim)
        self.ffn = BitFFN(embed_dim, hidden_dim)
    
    def forward(self, x):
        # Pre-norm architecture
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class SubLayerNorm(nn.Module):
    """BitNet's simplified LayerNorm"""
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        return (x - mean) * self.gamma
```

### 6.6 Step 6: Complete BitNet Model

```python
class BitNet(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_layers, num_heads, hidden_dim):
        super().__init__()
        
        # Token embedding (NOT quantized)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Transformer blocks
        self.layers = nn.ModuleList([
            BitBlock(embed_dim, num_heads, hidden_dim)
            for _ in range(num_layers)
        ])
        
        # Final layer norm
        self.ln_f = SubLayerNorm(embed_dim)
        
        # Output head (BitLinear)
        self.lm_head = BitLinear(embed_dim, vocab_size)
    
    def forward(self, input_ids, labels=None):
        # Embed tokens
        x = self.embedding(input_ids)
        
        # Forward through blocks
        for layer in self.layers:
            x = layer(x)
        
        # Final norm and projection
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        # Compute loss if labels provided
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1)
            )
            return logits, loss
        
        return logits, None
```

---

## 7. Training Dynamics

### 7.1 How Training Works

During training, something interesting happens:

```python
# Epoch 1: Weights are random
weights = [0.23, -0.45, 0.12, -0.78, 0.34]

# Epoch 10: Weights start clustering
weights = [0.31, -0.52, 0.08, -0.71, 0.41]

# Epoch 50: Weights approach {-1, 0, +1}
weights = [0.95, -0.98, 0.12, -0.89, 0.92]

# Epoch 100: Weights are ternary!
weights_quantized = [1, -1, 0, -1, 1]
```

### 7.2 The S-Curve Loss

Ternary models have a characteristic S-shaped loss curve:

```
Loss
 |
10|\
  | \
  |  \        (slow descent)
  |   \______
  |          \_____ (rapid drop when weights become ternary)
  |                \____
 3|____________________\___
  |_________________________ Steps
     0    50k   100k  150k
```

**Why?**

- **Phase 1 (0-50k)**: Weights are continuous, learning representation
- **Phase 2 (50k-100k)**: Weights start quantizing, rapid improvement
- **Phase 3 (100k+)**: Weights are ternary, fine-tuning

### 7.3 Weight Distribution Evolution

```python
# Early training
{-1: 10%, 0: 20%, +1: 10%}  # Mostly non-ternary

# Mid training
{-1: 25%, 0: 30%, +1: 25%}  # Approaching ternary

# Late training
{-1: 40%, 0: 20%, +1: 40%}  # True ternary!
```

### 7.4 Learning Rate Considerations

Ternary networks need **higher learning rates**:

```python
# Standard FP32 training
lr = 1e-4

# BitNet training
lr = 3e-4  # 3x higher!
```

**Why?** Quantization acts as noise, so we need stronger gradients.

---

## 8. Practical Considerations

### 8.1 When to Use Ternary?

**Good for:**
- Edge deployment (limited memory)
- Inference on CPU/mobile
- Large models where memory is bottleneck
- Batch inference (many requests)

**Not ideal for:**
- Small models (< 100M params)
- Research requiring full precision
- Tasks requiring maximum accuracy

### 8.2 Accuracy vs Memory Tradeoff

```
Precision | Memory | Accuracy | Speed
----------|--------|----------|-------
FP32      | 100%   | 100%     | 1x
FP16      | 50%    | 99.9%    | 1.5x
INT8      | 25%    | 99.5%    | 2x
Ternary   | 5%     | 97-99%   | 2-3x
```

### 8.3 Debugging Tips

**Problem**: Loss doesn't decrease

**Solution**: Check weight distribution
```python
# Should see clustering around {-1, 0, +1}
import matplotlib.pyplot as plt
plt.hist(model.layers[0].attn.q_proj.weight.detach().cpu().flatten())
plt.show()
```

**Problem**: Exploding gradients

**Solution**: Use gradient clipping
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

**Problem**: Slow convergence

**Solution**: Increase learning rate
```python
# Ternary needs higher LR
optimizer = AdamW(model.parameters(), lr=3e-4)  # Not 1e-4
```

### 8.4 Mixed Precision Training

Always use BF16 as base precision:

```python
# Model in BF16
model = model.to(torch.bfloat16)

# Quantization happens on BF16 weights
# But quantized values are ternary

# Mixed precision autocast
with torch.autocast('cuda', dtype=torch.bfloat16):
    output = model(input)
```

---

## 9. Advanced Topics

### 9.1 Grouped Query Attention (GQA)

BitNet uses GQA to reduce memory:

```python
# Standard Multi-Head Attention
num_heads = 8
num_kv_heads = 8  # Each head has its own K, V

# Grouped Query Attention
num_heads = 8
num_kv_heads = 2  # 4 query heads share 1 KV head

# Memory savings: 8/2 = 4x for K, V caches
```

### 9.2 Rotary Position Embeddings (RoPE)

BitNet uses RoPE instead of learned position embeddings:

```python
def apply_rope(x, seq_len, head_dim):
    # Compute frequencies
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2) / head_dim))
    
    # Compute positions
    positions = torch.arange(seq_len)
    
    # Apply rotation
    freqs = torch.einsum('i,j->ij', positions, inv_freq)
    cos, sin = freqs.cos(), freqs.sin()
    
    # Rotate query/key
    return rotate_half(x, cos, sin)
```

### 9.3 Custom CUDA Kernels (Future)

Theoretical speedup with addition-only kernels:

```python
# Current: Uses multiplication
output = input @ weight  # MatMul

# Future: Addition-only for ternary
# weight ∈ {-1, 0, +1}
# output = sum(input where weight=1) - sum(input where weight=-1)
# No multiplication needed!
```

**But**: Current GPUs don't have dedicated hardware for this. Custom CUDA kernels needed.

### 9.4 Distillation from FP32 Teacher

Train ternary student from FP32 teacher:

```python
# Teacher (FP32, pretrained)
teacher = load_pretrained_model()

# Student (ternary)
student = BitNet(...)

# Distillation loss
with torch.no_grad():
    teacher_logits = teacher(input)

student_logits = student(input)

# Combined loss
loss = 0.5 * F.cross_entropy(student_logits, labels) + \
       0.5 * F.kl_div(student_logits, teacher_logits)
```

---

## 10. Hands-On Exercises

### Exercise 1: Visualize Quantization

```python
import torch
import matplotlib.pyplot as plt

# Create random weights
weights = torch.randn(1000)

# Quantize
def quantize_ternary(w):
    scale = w.abs().mean()
    return torch.clamp(torch.round(w / scale), -1, 1) * scale

quantized = quantize_ternary(weights)

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.hist(weights.numpy(), bins=50)
ax1.set_title('Original Weights (FP32)')
ax1.set_xlabel('Value')

ax2.hist(quantized.numpy(), bins=50)
ax2.set_title('Quantized Weights (Ternary)')
ax2.set_xlabel('Value')

plt.tight_layout()
plt.savefig('quantization_visualization.png')
plt.show()

# Question: What do you observe?
```

### Exercise 2: Implement STE

```python
import torch

class STEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        # Quantize to {-1, 0, +1}
        return torch.clamp(torch.round(input), -1, 1)
    
    @staticmethod
    def backward(ctx, grad_output):
        # Pass gradient through unchanged
        return grad_output

# Test
weight = torch.tensor([0.3, 0.7, -0.2, 1.5], requires_grad=True)

# Forward
quantized = STEFunction.apply(weight)
print(f"Quantized: {quantized}")  # [0, 1, 0, 1]

# Backward
loss = quantized.sum()
loss.backward()

print(f"Gradient: {weight.grad}")  # [1, 1, 1, 1]
# Gradient flows through even though we quantized!
```

### Exercise 3: Train a Tiny BitNet

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Tiny dataset
X = torch.randint(0, 100, (1000, 10))  # 1000 samples, seq_len=10
y = torch.randint(0, 100, (1000, 10))

# Tiny BitNet
model = BitNet(
    vocab_size=100,
    embed_dim=32,
    num_layers=2,
    num_heads=2,
    hidden_dim=64
)

# Train
optimizer = optim.AdamW(model.parameters(), lr=1e-3)

for epoch in range(10):
    logits, loss = model(X, y)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
    
    # Check weight distribution
    with torch.no_grad():
        w = model.layers[0].attn.q_proj.weight
        w_q = torch.clamp(torch.round(w / w.abs().mean()), -1, 1)
        unique, counts = torch.unique(w_q, return_counts=True)
        print(f"  Weight distribution: {dict(zip(unique.tolist(), counts.tolist()))}")
```

### Exercise 4: Compare FP32 vs Ternary

```python
# Train same model in FP32 and Ternary
# Compare:
# 1. Final loss
# 2. Training speed
# 3. Memory usage
# 4. Weight distribution

# Hint: Use torch.cuda.memory_allocated() for memory
```

---

## Summary: Key Takeaways

1. **Ternary = 3 values**: {-1, 0, +1}, only 1.58 bits per weight
2. **STE enables training**: Gradients flow through non-differentiable quantization
3. **Absmean scaling**: Normalizes weights across layers
4. **No bias**: Simplifies architecture, works better with quantization
5. **ReLU² activation**: Better than GeLU for ternary networks
6. **Higher learning rate**: Ternary needs 2-3x higher LR than FP32
7. **S-curve loss**: Characteristic training dynamics
8. **20x memory savings**: But 1-3% accuracy drop

---

## Further Reading

### Papers
1. [BitNet: Scaling 1-bit Transformers for LLMs](https://arxiv.org/abs/2310.11453)
2. [The Era of 1-bit LLMs](https://arxiv.org/abs/2402.17764)
3. [BitNet b1.58 2B4T](https://arxiv.org/abs/2504.12285)

### Code
1. [Microsoft BitNet](https://github.com/microsoft/BitNet)
2. Our implementation: `02_bitnet_ternary/src/bitnet_pure_ternary.py`

### Tutorials
1. [Quantization Deep Dive](https://pytorch.org/docs/stable/quantization.html)
2. [STE Explained](https://arxiv.org/abs/1903.05662)

---

**Congratulations!** You now understand ternary LLMs from fundamentals to implementation. Start with the exercises, then train your own BitNet model!

**Questions?** Check `02_bitnet_ternary/README.md` for practical details.