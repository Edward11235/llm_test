#!/usr/bin/env python3
"""
150M LLM: pretrain + SFT in one shot.
Usage: python go.py
"""
import os, sys, math, time, json, copy
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm
from datasets import load_dataset

from model import GPT, GPTConfig
from data import ParquetIterable as BaseParquetIterable, collate_fn as base_collate_fn, load_tokenizer

# ---------------------------------------------------------------------------
# Config (tweak these)
# ---------------------------------------------------------------------------
BATCH_SIZE = 4              # per-step batch size (adjust for VRAM: 4 fits 16GB)
GRAD_ACCUM = 8              # gradient accumulation steps (eff batch = 32)
MAX_SEQ_LEN = 1024
LR = 3e-4
MIN_LR_FRAC = 0.1
WARMUP_STEPS = 200
TOTAL_EPOCHS = 5
SAVE_EVERY_STEPS = 1000
SFT_STEPS = 20000
SFT_LR = 3e-5
SFT_WARMUP = 500
SFT_BATCH = 4
SFT_ACCUM = 8

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
SFT_DIR = os.path.join(BASE_DIR, "sft")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(SFT_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# =========================================================================
# 1. BUILD MODEL
# =========================================================================
print("\n" + "=" * 60)
print("BUILDING MODEL")
print("=" * 60)
config = GPTConfig(vocab_size=32768, n_positions=MAX_SEQ_LEN)
model = GPT(config).to(device)
print(f"Parameters: {model.param_count()/1e6:.1f}M")
model = torch.compile(model, dynamic=False)

# =========================================================================
# 2. PRETRAIN
# =========================================================================
print("\n" + "=" * 60)
print("PRETRAINING")
print("=" * 60)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1,
)

dataset = BaseParquetIterable(split="train", max_seq_len=MAX_SEQ_LEN, epoch_mult=TOTAL_EPOCHS)
loader = DataLoader(
    dataset, batch_size=BATCH_SIZE,
    collate_fn=lambda b: base_collate_fn(b, MAX_SEQ_LEN, pad_id=32759),
    num_workers=0, pin_memory=(device == "cuda"),
)

opt_per_epoch = 677888 // (BATCH_SIZE * GRAD_ACCUM)
total_opt = opt_per_epoch * TOTAL_EPOCHS
print(f"Steps: ~{total_opt} | Eff batch: {BATCH_SIZE*GRAD_ACCUM} | Tokens: ~{total_opt * BATCH_SIZE * GRAD_ACCUM * MAX_SEQ_LEN / 1e9:.2f}B")

def get_lr(it):
    if it < WARMUP_STEPS:
        return LR * (it + 1) / WARMUP_STEPS
    p = (it - WARMUP_STEPS) / max(total_opt - WARMUP_STEPS, 1)
    return LR * (MIN_LR_FRAC + 0.5 * (1 - MIN_LR_FRAC) * (1 + math.cos(math.pi * min(p, 1))))

model.train()
pbar = tqdm(total=total_opt, desc="Pretrain", unit="step")
step = 0
opt_step = 0
optimizer.zero_grad()
data_iter = iter(loader)
running_loss = 0.0
loss_count = 0
best_loss = float('inf')
start_time = time.time()

while opt_step < total_opt:
    try:
        x, y = next(data_iter)
    except StopIteration:
        break
    except Exception as e:
        continue

    x, y = x.to(device), y.to(device)
    with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
        logits, loss = model(x, targets=y, use_ckpt=True)
    (loss / GRAD_ACCUM).backward()

    running_loss += loss.item()
    loss_count += 1

    if (step + 1) % GRAD_ACCUM == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr_val = get_lr(opt_step)
        for g in optimizer.param_groups:
            g['lr'] = lr_val
        optimizer.step()
        optimizer.zero_grad()
        opt_step += 1

        avg_loss = running_loss / max(loss_count, 1)
        running_loss = 0.0
        loss_count = 0
        pbar.update(1)
        pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'lr': f'{lr_val:.2e}'})

        if opt_step % SAVE_EVERY_STEPS == 0:
            ckpt = os.path.join(CKPT_DIR, f'model_step_{opt_step}.pt')
            torch.save(model.state_dict(), ckpt)
            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(model.state_dict(), os.path.join(CKPT_DIR, 'model_best.pt'))
            print(f"\nSaved step {opt_step} (loss={avg_loss:.4f})")

    step += 1

pbar.close()
torch.save(model.state_dict(), os.path.join(CKPT_DIR, 'model_final.pt'))
elapsed = time.time() - start_time
print(f"\nPretrain done: {opt_step} steps in {elapsed:.0f}s ({opt_step*BATCH_SIZE*GRAD_ACCUM*MAX_SEQ_LEN/elapsed:.0f} tok/s)")

# =========================================================================
# 3. SFT
# =========================================================================
print("\n" + "=" * 60)
print("SUPERVISED FINE-TUNING (SFT)")
print("=" * 60)

# Re-init optimizer for SFT
optimizer = torch.optim.AdamW(model.parameters(), lr=SFT_LR, weight_decay=0.01)

# Tokenizer for conversation rendering
tokenizer = load_tokenizer()
BOS = 32759
USER_S = 32760
USER_E = 32761
ASST_S = 32762
ASST_E = 32763

IDENTITY_PATH = os.path.expanduser("~/.cache/nanochat/identity_conversations.jsonl")

class SFTDataset(IterableDataset):
    def __init__(self, split="train", max_len=512):
        self.max_len = max_len
        print(f"Loading SmolTalk ({split})...")
        self.data = load_dataset("HuggingFaceTB/smol-smoltalk", split=split, streaming=True)
        self.identity = []
        if os.path.exists(IDENTITY_PATH):
            with open(IDENTITY_PATH) as f:
                for line in f:
                    try: self.identity.append(json.loads(line))
                    except: pass
            print(f"Identity: {len(self.identity)} convos")
    def __iter__(self):
        for ex in self.data:
            ids, mask = self._render(ex["messages"])
            if len(ids) < 10: continue
            yield ids, mask
        for _ in range(5):
            for ex in self.identity:
                msgs = ex if isinstance(ex, list) else ex.get("messages", [])
                ids, mask = self._render(msgs)
                if len(ids) < 10: continue
                yield ids, mask
    def _render(self, messages, max_tokens=512):
        ids, mask = [], []
        if messages[0]["role"] == "system":
            messages = copy.deepcopy(messages)
            assert messages[1]["role"] == "user"
            messages[1]["content"] = messages[0]["content"] + "\n\n" + messages[1]["content"]
            messages = messages[1:]
        ids.append(BOS); mask.append(0)
        for msg in messages:
            role, content = msg["role"], msg["content"]
            if role == "user":
                v = tokenizer.encode_ordinary(content)
                ids.append(USER_S); mask.append(0)
                ids.extend(v); mask.extend([0]*len(v))
                ids.append(USER_E); mask.append(0)
            elif role == "assistant":
                v = tokenizer.encode_ordinary(content)
                ids.append(ASST_S); mask.append(0)
                ids.extend(v); mask.extend([1]*len(v))
                ids.append(ASST_E); mask.extend([1])
        return ids[:max_tokens], mask[:max_tokens]

def sft_collate(batch, max_len=512):
    B = len(batch)
    pt = torch.full((B, max_len), BOS, dtype=torch.long)
    pm = torch.zeros(B, max_len, dtype=torch.float)
    for i, (ids, mask) in enumerate(batch):
        L = min(len(ids), max_len)
        pt[i, :L] = torch.tensor(ids[:L], dtype=torch.long)
        pm[i, :L] = torch.tensor(mask[:L], dtype=torch.float)
    return pt[:, :-1].contiguous(), pt[:, 1:].contiguous(), pm[:, 1:].contiguous()

sft_dataset = SFTDataset(split="train", max_len=512)
sft_loader = DataLoader(
    sft_dataset, batch_size=SFT_BATCH,
    collate_fn=lambda b: sft_collate(b, max_len=512), num_workers=0,
)

sft_opt_steps = SFT_STEPS // SFT_ACCUM
print(f"Steps: {sft_opt_steps} | Eff batch: {SFT_BATCH*SFT_ACCUM} convos")

def get_sft_lr(s):
    if s < SFT_WARMUP:
        return SFT_LR * (s + 1) / SFT_WARMUP
    p = (s - SFT_WARMUP) / max(sft_opt_steps - SFT_WARMUP, 1)
    return SFT_LR * max(0.1, 0.5 * (1 + math.cos(math.pi * min(p, 1))))

model.train()
pbar = tqdm(total=sft_opt_steps, desc="SFT", unit="step")
step = 0
opt_step = 0
model.zero_grad()
data_iter = iter(sft_loader)

while step < SFT_STEPS:
    try:
        x, y, m = next(data_iter)
    except StopIteration:
        data_iter = iter(sft_loader)
        continue
    x, y, m = x.to(device), y.to(device), m.to(device)
    with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
        logits, _ = model(x, use_ckpt=True)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction='none')
        loss = loss.view(x.size(0), x.size(1))
        loss = (loss * m).sum() / m.sum().clamp(min=1)
    (loss / SFT_ACCUM).backward()
    if (step + 1) % SFT_ACCUM == 0:
        eff = step // SFT_ACCUM
        lr_val = get_sft_lr(eff)
        for g in optimizer.param_groups:
            g['lr'] = lr_val
        optimizer.step()
        model.zero_grad()
        opt_step += 1
        pbar.update(1)
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    step += 1

pbar.close()
torch.save(model.state_dict(), os.path.join(SFT_DIR, 'sft_final.pt'))
print(f"\nSFT done! -> {SFT_DIR}/sft_final.pt")
print("\nChat: python chat.py")
