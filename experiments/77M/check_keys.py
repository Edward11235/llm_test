#!/usr/bin/env python3
"""Check if SFT model and chat model have same key structure"""
import torch, sys
sys.path.insert(0, '.')

# Load sft script model
exec(open('sft_77m.py').read().split("if __name__")[0])
config = ModelConfig()
m1 = GPTModel(config)
s1 = set(m1.state_dict().keys())

# Load chat script model  
exec(open('chat_77m_sft.py').read().split("if __name__")[0].split("import sys")[0])
config2 = ModelConfig()
m2 = GPTModel(config2)
s2 = set(m2.state_dict().keys())

mis1 = s1 - s2
mis2 = s2 - s1
if mis1:
    print(f"In SFT model only: {mis1}")
if mis2:
    print(f"In chat model only: {mis2}")
if not mis1 and not mis2:
    print("✅ Models match!")
print(f"SFT: {len(s1)} keys, Chat: {len(s2)} keys")

# Now load checkpoint and check keys
ckpt = torch.load('sft/sft_final.pt', map_location='cpu', weights_only=True)
sd = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
sd = {k.replace('_orig_mod.', ''): v for k, v in sd.items()}
ck = set(sd.keys())
mis_ckpt = s1 - ck
mis_model = ck - s1
if mis_ckpt:
    print(f"In model but not in checkpoint: {mis_ckpt}")
if mis_model:
    print(f"In checkpoint but not in model: {mis_model}")
if not mis_ckpt and not mis_model:
    print("✅ Checkpoint and model match perfectly!")
