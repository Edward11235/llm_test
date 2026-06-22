#!/usr/bin/env python3
"""Continue SFT from v11 checkpoint with canonical data."""
import sys, os, pickle, torch
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from model import make_model
from tokenizer import LeetCodeTokenizer, BOS_ID, EOS_ID
from torch.utils.data import DataLoader, TensorDataset

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')

# Load v11 checkpoint
ckpt = torch.load('runs/sft_200m_v11/model_final.pt', map_location=device)
config = ckpt['config']
model, _ = make_model(**{k:v for k,v in config.items() if k in 
    ['vocab_size','n_positions','n_embd','n_layer','n_head','n_kv_head','n_inner']}, device=device)
model.load_state_dict(ckpt['model_state_dict'])
print(f'Loaded v11 model ({sum(p.numel() for p in model.parameters())/1e6:.1f}M)')

# Load canonical data
with open('data/sequences_canonical.pkl', 'rb') as f:
    seqs = pickle.load(f)
print(f'Loaded {len(seqs)} canonical sequences')

# Prepare dataset
max_len = max(len(s) for s in seqs)
data = torch.zeros((len(seqs), max_len), dtype=torch.long)
for i, s in enumerate(seqs):
    data[i, :len(s)] = torch.tensor(s)

dataset = TensorDataset(data)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# Training setup
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
out_dir = 'runs/sft_canonical_v2'
os.makedirs(out_dir, exist_ok=True)

print(f'Training for 500 steps on canonical data...')
model.train()
step = 0
for epoch in range(20):
    for batch in loader:
        x = batch[0][:, :-1].to(device)
        y = batch[0][:, 1:].to(device)
        logits, loss = model(x, targets=y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        if step % 50 == 0:
            print(f'  Step {step} | loss={loss.item():.4f}', flush=True)
        if step >= 500:
            break
    if step >= 500:
        break

# Save
torch.save({
    'model_state_dict': model.state_dict(),
    'config': config,
}, f'{out_dir}/model_final.pt')
print(f'\nModel saved to {out_dir}/model_final.pt')
