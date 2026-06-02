# Ternary LLM with NVPF4 Quantization

50M parameter LLM with 4-bit quantization for RTX 5080.

## Architecture

Based on BitNet b1.58:
- NVPF4 4-bit quantization (ternary-like weights)
- RMSNorm (no bias)
- Rotary Position Embeddings (RoPE)
- SwiGLU activation
- No positional embeddings (uses RoPE)

## Files

- `model.py` - Ternary LLM architecture
- `train.py` - Training script
- `dataset.py` - Data loading
- `config.py` - Configuration
- `inference.py` - Text generation

## Quick Start

```bash
# Test model
python model.py

# Train
python train.py --train_data data/train.txt --val_data data/val.txt

# Generate
python inference.py --model_path outputs/best_model.pt --prompt "Hello"
```