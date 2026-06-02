#!/usr/bin/env python3
"""
SFT for 150M model — nanochat-style (special tokens + loss masking).
Uses SmolTalk data + identity conversations.
Usage: python sft.py
"""
import os, sys, json, math, time, copy
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from datasets import load_dataset
from tqdm import tqdm

from model import GPT, GPTConfig
from data import load_tokenizer

# ---------------------------------------------------------------------------
# Tokenizer with special tokens (nanochat)
# ---------------------------------------------------------------------------
tokenizer = load_tokenizer()

# nanochat special token IDs
BOS = 32759   # <|bos|>
USER_S = 32760  # <|user_start|>
USER_E = 32761  # <|user_end|>
ASST_S = 32762  # <|assistant_start|>
ASST_E = 32763  # <|assistant_end|>

VOCAB_SIZE = 32768
print(f"Vocab: {VOCAB_SIZE}")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device=='cuda' else 'N/A'}")

config = GPTConfig(vocab_size=VOCAB_SIZE, n_positions=1024)
model = GPT(config).to(device)
total = model.param_count()
print(f"Model: {total/1e6:.1f}M params")

# ---------------------------------------------------------------------------
# Conversation rendering (nanochat-style)
# ---------------------------------------------------------------------------
def render_conversation(messages, max_tokens=1024):
    """Convert messages to (token_ids, loss_mask) like nanochat."""
    ids, mask = [], []

    # Merge system message into first user message
    if messages[0]["role"] == "system":
        messages = copy.deepcopy(messages)
        assert messages[1]["role"] == "user"
        messages[1]["content"] = messages[0]["content"] + "\n\n" + messages[1]["content"]
        messages = messages[1:]

    ids.append(BOS)
    mask.append(0)

    for i, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]

        if role == "user":
            value_ids = tokenizer.encode_ordinary(content)
            ids.extend([USER_S]); mask.extend([0])
            ids.extend(value_ids); mask.extend([0]*len(value_ids))
            ids.extend([USER_E]); mask.extend([0])
        elif role == "assistant":
            value_ids = tokenizer.encode_ordinary(content)
            ids.extend([ASST_S]); mask.extend([0])
            ids.extend(value_ids); mask.extend([1]*len(value_ids))
            ids.extend([ASST_E]); mask.extend([1])

    ids = ids[:max_tokens]
    mask = mask[:max_tokens]
    return ids, mask

# ---------------------------------------------------------------------------
# SFT Dataset (SmolTalk)
# ---------------------------------------------------------------------------
IDENTITY_PATH = os.path.expanduser("~/.cache/nanochat/identity_conversations.jsonl")

class SFTDataset(IterableDataset):
    def __init__(self, split="train", max_len=1024):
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
            ids, mask = render_conversation(ex["messages"], self.max_len)
            if len(ids) < 10: continue
            yield ids, mask
        # Identity data repeated 5x
        for _ in range(5):
            for ex in self.identity:
                msgs = ex if isinstance(ex, list) else ex.get("messages", [])
                ids, mask = render_conversation(msgs, self.max_len)
                if len(ids) < 10: continue
                yield ids, mask

def collate_fn(batch, max_len=512):
    """Pad and shift for autoregressive training with loss mask."""
    pad_id = BOS
    B = len(batch)
    pt = torch.full((B, max_len), pad_id, dtype=torch.long)
    pm = torch.zeros(B, max_len, dtype=torch.float)
    for i, (ids, mask) in enumerate(batch):
        L = min(len(ids), max_len)
        pt[i, :L] = torch.tensor(ids[:L], dtype=torch.long)
        pm[i, :L] = torch.tensor(mask[:L], dtype=torch.float)
    # Shift: inputs = tokens[:-1], targets = tokens[1:]
    return pt[:, :-1].contiguous(), pt[:, 1:].contiguous(), pm[:, 1:].contiguous()

# ---------------------------------------------------------------------------
# Training (guarded)
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    BATCH_SIZE = 4
    GRAD_ACCUM = 8
    LR = 3e-5
    NUM_STEPS = 20000
    WARMUP = 500
    NUM_OPT_STEPS = NUM_STEPS // GRAD_ACCUM

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    def get_lr(s):
        if s < WARMUP:
            return LR * (s + 1) / WARMUP
        total_opt = NUM_OPT_STEPS
        p = (s - WARMUP) / max(total_opt - WARMUP, 1)
        return LR * max(0.1, 0.5 * (1 + math.cos(math.pi * min(p, 1))))

    dataset = SFTDataset(split="train", max_len=512)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE,
                        collate_fn=lambda b: collate_fn(b, max_len=512),
                        num_workers=0)

    print(f"\nSFT: batch={BATCH_SIZE}, accum={GRAD_ACCUM}, steps={NUM_STEPS}, seq=512")
    print(f"Effective batch: {BATCH_SIZE * GRAD_ACCUM} convos/step")

    model.train()
    model = torch.compile(model, dynamic=False)

    pbar = tqdm(total=NUM_OPT_STEPS, desc="SFT")
    step = 0
    optimizer.zero_grad()
    data_iter = iter(loader)

    while step < NUM_STEPS:
        try:
            x, y, m = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            continue

        x, y, m = x.to(device), y.to(device), m.to(device)

        with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
            logits, _ = model(x, use_ckpt=True)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction='none')
            loss = loss.view(x.size(0), x.size(1))
            loss = (loss * m).sum() / m.sum().clamp(min=1)

        (loss / GRAD_ACCUM).backward()

        if (step + 1) % GRAD_ACCUM == 0:
            eff = step // GRAD_ACCUM
            lr = get_lr(eff)
            for g in optimizer.param_groups:
                g['lr'] = lr
            optimizer.step()
            optimizer.zero_grad()
            pbar.update(1)
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        step += 1

    pbar.close()

    SAVE_DIR = os.path.join(os.path.dirname(__file__), "sft")
    os.makedirs(SAVE_DIR, exist_ok=True)
    final_path = os.path.join(SAVE_DIR, 'sft_final.pt')
    torch.save(model.state_dict(), final_path)
    print(f"\nDone! Model -> {final_path}")
