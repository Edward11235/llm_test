#!/usr/bin/env python3
"""Continue from v11, more steps with canonical data."""
import sys, os, pickle, torch
sys.path.insert(0, '/home/edward/桌面/llm_test/leetcode_small')
sys.path.insert(1, '/home/edward/桌面/llm_test/experiments/leetcodeformer')
from model import make_model
from tokenizer import LeetCodeTokenizer
from torch.utils.data import DataLoader, TensorDataset

device = 'cuda'
ckpt = torch.load('runs/sft_200m_v11/model_final.pt', map_location=device)
config = ckpt['config']
model, _ = make_model(**{k:v for k,v in config.items() if k in 
    ['vocab_size','n_positions','n_embd','n_layer','n_head','n_kv_head','n_inner']}, device=device)
model.load_state_dict(ckpt['model_state_dict'])
print(f'Model: {sum(p.numel() for p in model.parameters())/1e6:.1f}M')

with open('data/sequences_canonical.pkl', 'rb') as f:
    seqs = pickle.load(f)
print(f'Data: {len(seqs)} sequences')

max_len = max(len(s) for s in seqs)
data = torch.zeros((len(seqs), max_len), dtype=torch.long)
for i, s in enumerate(seqs):
    data[i, :len(s)] = torch.tensor(s)

loader = DataLoader(TensorDataset(data), batch_size=4, shuffle=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)

out_dir = 'runs/sft_canonical_v3'
os.makedirs(out_dir, exist_ok=True)
print('Training 3000 steps...')
model.train()
step = 0
for epoch in range(200):
    for batch in loader:
        x = batch[0][:, :-1].to(device)
        y = batch[0][:, 1:].to(device)
        logits, loss = model(x, targets=y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        if step % 200 == 0:
            print(f'  Step {step} | loss={loss.item():.6f}', flush=True)
        if step >= 3000:
            break
    if step >= 3000:
        break

torch.save({'model_state_dict': model.state_dict(), 'config': config},
           f'{out_dir}/model_final.pt')
print(f'Saved to {out_dir}/model_final.pt')
