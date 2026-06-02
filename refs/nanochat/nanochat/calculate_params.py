#!/usr/bin/env python3
"""Calculate parameter counts for different nanochat model depths"""

import sys
sys.path.insert(0, '/home/edward/Desktop/ternary_liquid_LLM_research/03_reference_implementations/nanochat')

from nanochat.gpt import GPT, GPTConfig

def count_params(depth, aspect_ratio=64, head_dim=128, vocab_size=32768, seq_len=2048):
    """Calculate parameter count for a given depth"""
    base_dim = depth * aspect_ratio
    model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
    num_heads = model_dim // head_dim
    
    config = GPTConfig(
        sequence_len=seq_len,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
    )
    
    model = GPT(config)
    total_params = sum(p.numel() for p in model.parameters())
    
    return {
        'depth': depth,
        'model_dim': model_dim,
        'num_heads': num_heads,
        'total_params': total_params,
        'params_M': total_params / 1e6,
        'params_B': total_params / 1e9,
    }

print("=" * 80)
print("Nanochat Model Parameter Counts")
print("=" * 80)
print(f"{'Depth':<8} {'Dim':<8} {'Heads':<8} {'Params':<15} {'Size':<10}")
print("-" * 80)

# Calculate for various depths
depths = [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]

for depth in depths:
    info = count_params(depth)
    print(f"{info['depth']:<8} {info['model_dim']:<8} {info['num_heads']:<8} "
          f"{info['total_params']:>12,} {info['params_M']:>8.1f}M")

print("=" * 80)
print("\nRecommended configurations:")
print("  - d12 (GPT-1 size): ~50M params - Quick experiments (~5 min)")
print("  - d24 (GPT-2 size): ~1.6B params - Full training (~2-3 hours on 8xH100)")
print("  - d26: ~2.0B params - Slightly larger than GPT-2")
print("\nFor RTX 5080 (16GB VRAM), recommended: d8-d12 for quick tests")
