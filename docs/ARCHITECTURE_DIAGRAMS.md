# BitNet Architecture Diagram

## Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        BitNet Model                          │
│                                                               │
│  Input Tokens [B, T]                                         │
│       │                                                       │
│       ▼                                                       │
│  ┌─────────────┐                                             │
│  │  Embedding  │  (FP16, NOT quantized)                      │
│  │  [B,T,d]    │                                             │
│  └─────────────┘                                             │
│       │                                                       │
│       ▼                                                       │
│  ┌─────────────────────────────────────────┐                │
│  │         BitBlock × N layers              │                │
│  │                                          │                │
│  │  ┌────────────────────────────────┐    │                │
│  │  │    SubLayerNorm                 │    │                │
│  │  │    (x - mean) * gamma           │    │                │
│  │  └────────────────────────────────┘    │                │
│  │           │                              │                │
│  │           ▼                              │                │
│  │  ┌────────────────────────────────┐    │                │
│  │  │    BitAttention                │    │                │
│  │  │                                 │    │                │
│  │  │  Q ──┐                         │    │                │
│  │  │  K ──┼─→ Attention ──→ Output  │    │                │
│  │  │  V ──┘                         │    │                │
│  │  │                                 │    │                │
│  │  │  All projections: BitLinear     │    │                │
│  │  │  Weights: {-1, 0, +1}          │    │                │
│  │  │  Activations: INT8             │    │                │
│  │  └────────────────────────────────┘    │                │
│  │           │                              │                │
│  │           ▼                              │                │
│  │  ┌────────────────────────────────┐    │                │
│  │  │    SubLayerNorm                 │    │                │
│  │  └────────────────────────────────┘    │                │
│  │           │                              │                │
│  │           ▼                              │                │
│  │  ┌────────────────────────────────┐    │                │
│  │  │    BitFFN                       │    │                │
│  │  │                                 │    │                │
│  │  │  x ──→ BitLinear ──→ ReLU²     │    │                │
│  │  │       ──→ BitLinear ──→ out    │    │                │
│  │  └────────────────────────────────┘    │                │
│  │                                          │                │
│  └─────────────────────────────────────────┘                │
│       │                                                       │
│       ▼                                                       │
│  ┌─────────────┐                                             │
│  │ SubLayerNorm│                                             │
│  └─────────────┘                                             │
│       │                                                       │
│       ▼                                                       │
│  ┌─────────────┐                                             │
│  │  BitLinear  │  (LM Head)                                  │
│  │  [B,T,vocab]│                                             │
│  └─────────────┘                                             │
│       │                                                       │
│       ▼                                                       │
│  Output Logits [B, T, vocab_size]                            │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

## BitLinear Layer Detail

```
┌───────────────────────────────────────────────┐
│              BitLinear Layer                   │
│                                                │
│  Input x [B, T, in_features]                  │
│       │                                        │
│       ▼                                        │
│  ┌──────────────┐                             │
│  │   RMSNorm    │                             │
│  └──────────────┘                             │
│       │                                        │
│       ▼                                        │
│  ┌──────────────────────────────────┐        │
│  │  Activation Quantization (INT8)  │        │
│  │                                   │        │
│  │  scale = 127 / max(|x|)          │        │
│  │  x_q = round(x * scale)          │        │
│  │  x_out = x_q / scale              │        │
│  │                                   │        │
│  │  STE: x + (x_q - x).detach()     │        │
│  └──────────────────────────────────┘        │
│       │                                        │
│       │  ┌────────────────────────────┐      │
│       │  │ Weight W [out, in]        │      │
│       │  │ (stored in BF16)          │      │
│       │  └────────────────────────────┘      │
│       │           │                            │
│       │           ▼                            │
│       │  ┌──────────────────────────────────┐│
│       │  │  Weight Quantization (Ternary)  ││
│       │  │                                   ││
│       │  │  scale = mean(|W|)               ││
│       │  │  W_q = round(W / scale)          ││
│       │  │  W_q = clamp(W_q, -1, 1)         ││
│       │  │  W_out = W_q * scale              ││
│       │  │                                   ││
│       │  │  STE: W + (W_q - W).detach()     ││
│       │  └──────────────────────────────────┘│
│       │           │                            │
│       └───────────┼────────────────────────────┘
│                   │                             │
│                   ▼                             │
│            ┌──────────────┐                   │
│            │  F.linear()   │                   │
│            │  x_q @ W_q    │                   │
│            └──────────────┘                   │
│                   │                             │
│                   ▼                             │
│  Output [B, T, out_features]                  │
│                                                │
└───────────────────────────────────────────────┘
```

## Quantization Process

### Weight Quantization

```
Original Weight Matrix (BF16):
┌─────────────────────────┐
│  0.23  -0.45   0.12    │
│ -0.78   0.34  -0.56    │
│  0.91  -0.23   0.67    │
└─────────────────────────┘
         │
         ▼ scale = mean(|W|) = 0.47
         │
┌─────────────────────────┐
│  0.49  -0.96   0.26    │  (scaled)
│ -1.66   0.72  -1.19    │
│  1.94  -0.49   1.43    │
└─────────────────────────┘
         │
         ▼ round()
         │
┌─────────────────────────┐
│  0     -1      0       │  (rounded)
│ -2      1     -1       │
│  2      0      1       │
└─────────────────────────┘
         │
         ▼ clamp(-1, 1)
         │
┌─────────────────────────┐
│  0     -1      0       │  (ternary!)
│ -1      1     -1       │
│  1      0      1       │
└─────────────────────────┘
         │
         ▼ dequantize (× 0.47)
         │
┌─────────────────────────┐
│  0.00  -0.47   0.00    │  (final)
│ -0.47   0.47  -0.47    │
│  0.47   0.00   0.47    │
└─────────────────────────┘
```

### Activation Quantization

```
Token Activations (per token):
┌──────────────────┐
│  2.5  -1.3  0.8  │  max = 2.5
│ -3.2   0.1  1.7  │
└──────────────────┘
         │
         ▼ scale = 127 / 2.5 = 50.8
         │
┌──────────────────┐
│ 127   -66    41  │  (scaled)
│ -163    5    86  │
└──────────────────┘
         │
         ▼ round & clamp(-128, 127)
         │
┌──────────────────┐
│  127   -66    41  │  (INT8)
│ -128    5    86   │
└──────────────────┘
         │
         ▼ dequantize (÷ 50.8)
         │
┌──────────────────┐
│  2.50  -1.30  0.81│  (final)
│ -2.52   0.10  1.69│
└──────────────────┘
```

## Training Flow

```
Forward Pass:
─────────────────────────────────────────
Input → Embed → BitBlock × N → LM Head → Logits
         │                        │
         │                        ▼
         │                  Loss = CE(logits, targets)
         │                        │
         └────────────────────────┘

Backward Pass (STE Magic):
─────────────────────────────────────────
Gradient flows through quantization!

∂Loss/∂W = ∂Loss/∂W_quantized

Even though W_quantized = round(W / scale) * scale
The gradient bypasses the round() function!

Why? Because of .detach():
  W + (W_q - W).detach()
  ↑       ↑
  │       └─ No gradient here
  └─ Gradient flows here
```

## Memory Comparison

```
Standard FP32 Model (50M params):
┌────────────────────────────────┐
│ ████████████████████████████  │ 200 MB
└────────────────────────────────┘

FP16 Model:
┌─────────────────┐
│ ████████████████│ 100 MB
└─────────────────┘

INT8 Model:
┌──────────┐
│ ████████ │ 50 MB
└──────────┘

BitNet Ternary:
┌────┐
│ ██ │ 10 MB (!!!)
└────┘

20x memory savings!
```

## Performance Comparison

```
Training Speed (it/s):
─────────────────────────────────
FP32:     ████████████ 10 it/s
FP16:     ████████████████████ 16 it/s
FP8:      ██████████████████████████ 22 it/s
Ternary:  ████████████████████████████████ 28 it/s (expected)

Training Time (50M params, 1 epoch):
─────────────────────────────────
FP32:     ████████████████████████████ 16 hours
FP16:     ████████████████ 8 hours
FP8:      ██████████ 4.5 hours
Ternary:  ███████ 2-3 hours (expected)
```

## Key Innovations

1. **Ternary Weights**: Only 3 values, 1.58 bits
2. **STE**: Enables training through quantization
3. **No Bias**: Simpler, works better
4. **ReLU²**: Better than GeLU for quantization
5. **SubLayerNorm**: Mean subtraction only
6. **GQA**: Memory-efficient attention
7. **RoPE**: Better position encoding

---

**See Also**: [TERNARY_LLM_TUTORIAL.md](TERNARY_LLM_TUTORIAL.md) for detailed explanations