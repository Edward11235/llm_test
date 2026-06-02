#!/usr/bin/env python3
"""
SFT for 77M GPT-2 model — proper nanochat-style implementation.
Uses special tokens for reliable loss masking.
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
from transformers import GPT2Tokenizer

# ---------------------------------------------------------------------------
# Model (same architecture, no tricks)
# ---------------------------------------------------------------------------
class ModelConfig:
    vocab_size = 50257
    n_positions = 1024
    n_embd = 512
    n_layer = 8
    n_head = 8
    n_inner = 2048
    layer_norm_epsilon = 1e-5

class AttentionBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_head, self.n_embd, self.head_dim = c.n_head, c.n_embd, c.n_embd // c.n_head
        self.c_attn = nn.Linear(c.n_embd, 3*c.n_embd)
        self.c_proj = nn.Linear(c.n_embd, c.n_embd)
        self.ln_1 = nn.LayerNorm(c.n_embd, eps=c.layer_norm_epsilon)
        self.attn_dropout, self.resid_dropout = nn.Dropout(0.1), nn.Dropout(0.1)
        self.register_buffer("mask", torch.tril(torch.ones(c.n_positions, c.n_positions)).view(1,1,c.n_positions,c.n_positions))
    def forward(self, x):
        B,T,C = x.size(); h = self.ln_1(x)
        qkv = self.c_attn(h); q,k,v = qkv.split(self.n_embd, dim=2)
        q = q.view(B,T,self.n_head,self.head_dim).transpose(1,2)
        k = k.view(B,T,self.n_head,self.head_dim).transpose(1,2)
        v = v.view(B,T,self.n_head,self.head_dim).transpose(1,2)
        att = (q@k.transpose(-2,-1)) * (1/math.sqrt(k.size(-1)))
        att = att.masked_fill(self.mask[:,:,:T,:T]==0, float('-inf'))
        att = F.softmax(att, dim=-1); att = self.attn_dropout(att)
        y = att@v; y = y.transpose(1,2).contiguous().view(B,T,C)
        return x + self.resid_dropout(self.c_proj(y))

class MLPBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln_2 = nn.LayerNorm(c.n_embd, eps=c.layer_norm_epsilon)
        self.c_fc = nn.Linear(c.n_embd, c.n_inner)
        self.c_proj = nn.Linear(c.n_inner, c.n_embd)
        self.act = nn.GELU(approximate='tanh'); self.dropout = nn.Dropout(0.1)
    def forward(self, x):
        return x + self.dropout(self.c_proj(self.act(self.c_fc(self.ln_2(x)))))

class TransformerBlock(nn.Module):
    def __init__(self, c): super().__init__(); self.attn=AttentionBlock(c); self.mlp=MLPBlock(c)
    def forward(self, x): return self.mlp(self.attn(x))

class GPTModel(nn.Module):
    def __init__(self, c):
        super().__init__(); self.c = c
        self.wte = nn.Embedding(c.vocab_size, c.n_embd)
        self.wpe = nn.Embedding(c.n_positions, c.n_embd)
        self.drop = nn.Dropout(0.1)
        self.blocks = nn.ModuleList([TransformerBlock(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.n_embd, eps=c.layer_norm_epsilon)
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
    def forward(self, x, targets=None, target_mask=None):
        B,T = x.size()
        tok = self.wte(x); pos = self.wpe(torch.arange(T, device=x.device))
        h = self.drop(tok+pos)
        for b in self.blocks: h = b(h)
        h = self.ln_f(h)
        logits = self.lm_head(h)  # (B,T,V)
        loss = None
        if targets is not None and target_mask is not None:
            # Standard cross-entropy with ignore_index for non-target positions
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                reduction='none'
            ).view(B, T)
            loss = (loss * target_mask).sum() / target_mask.sum().clamp(min=1)
        return {"loss": loss, "logits": logits}
    def generate(self, idx, max_new=200, temp=0.7, top_k=50, eos_id=None):
        for _ in range(max_new):
            logits = self.forward(idx[:,-self.c.n_positions:])["logits"]
            logit = logits[:,-1,:] / temp
            if top_k > 0:
                v,_ = torch.topk(logit, min(top_k, logit.size(-1)))
                logit[logit < v[:,[-1]]] = float('-inf')
            tok = torch.multinomial(F.softmax(logit, dim=-1), 1)
            idx = torch.cat([idx, tok], 1)
            if eos_id is not None and tok.item() == eos_id: break
        return idx

# ---------------------------------------------------------------------------
# Tokenizer with special tokens (like nanochat)
# ---------------------------------------------------------------------------
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# Register special conversation tokens
SPECIAL_TOKENS = [
    "<|user_start|>", "<|user_end|>",
    "<|assistant_start|>", "<|assistant_end|>",
]
num_added = tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
print(f"Added {num_added} special tokens")

# Get token IDs for special tokens (they'll be 50257, 50258, 50259, 50260)
USER_S = tokenizer.encode("<|user_start|>", add_special_tokens=False)
USER_E = tokenizer.encode("<|user_end|>", add_special_tokens=False)
ASST_S = tokenizer.encode("<|assistant_start|>", add_special_tokens=False)
ASST_E = tokenizer.encode("<|assistant_end|>", add_special_tokens=False)
BOS = tokenizer.bos_token_id or tokenizer.eos_token_id
tokenizer.pad_token = tokenizer.eos_token

# Since we added special tokens, vocab size changed
NEW_VOCAB = len(tokenizer)
print(f"New vocab: {NEW_VOCAB} (was 50257, +{NEW_VOCAB-50257})")

VOCAB_OFFSET = NEW_VOCAB - 50257  # e.g., +4

# ---------------------------------------------------------------------------
# Conversation rendering (matching nanochat's approach)
# ---------------------------------------------------------------------------
def render_conversation(messages, max_tokens=1024):
    """Convert messages to (token_ids, loss_mask) like nanochat."""
    ids, mask = [], []
    
    # Merge system message into first user message (like nanochat)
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
            value_ids = tokenizer.encode(content, add_special_tokens=False)
            ids.extend(USER_S); mask.extend([0]*len(USER_S))
            ids.extend(value_ids); mask.extend([0]*len(value_ids))
            ids.extend(USER_E); mask.extend([0]*len(USER_E))
        elif role == "assistant":
            value_ids = tokenizer.encode(content, add_special_tokens=False)
            ids.extend(ASST_S); mask.extend([0]*len(ASST_S))
            ids.extend(value_ids); mask.extend([1]*len(value_ids))
            ids.extend(ASST_E); mask.extend([1]*len(ASST_E))
    
    # Trim to max_tokens
    ids = ids[:max_tokens]
    mask = mask[:max_tokens]
    return ids, mask

# ---------------------------------------------------------------------------
# Load model and resize embeddings for extra tokens
# ---------------------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}\nGPU: {torch.cuda.get_device_name(0)}")

CKPT_PATH = "original/final_model_bf16.pt"
SAVE_DIR = "sft"
os.makedirs(SAVE_DIR, exist_ok=True)

print("\nLoading 77M model...")
config = ModelConfig()
config.vocab_size = NEW_VOCAB  # Account for new special tokens
model = GPTModel(config).to(device)

# Load checkpoint and resize embeddings
ckpt = torch.load(CKPT_PATH, map_location=device)
sd = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
sd = {k.replace('_orig_mod.', ''): v for k, v in sd.items()}

# Resize wte and lm_head for new tokens
with torch.no_grad():
    # Copy original weights into the larger embedding matrices
    model.wte.weight.data[:50257] = sd['wte.weight']
    model.lm_head.weight.data[:50257] = sd['lm_head.weight']
    # Initialize new special token embeddings
    if VOCAB_OFFSET > 0:
        torch.nn.init.normal_(model.wte.weight.data[50257:], 0, 0.02)
        torch.nn.init.normal_(model.lm_head.weight.data[50257:], 0, 0.02)

# Remove resized keys, load the rest
sd.pop('wte.weight', None)
sd.pop('lm_head.weight', None)
model.load_state_dict(sd, strict=False)
model = torch.compile(model, dynamic=False)
model.train()
total = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Loaded! {total/1e6:.1f}M trainable params")

# ---------------------------------------------------------------------------
# SFT Dataset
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
        for _ in range(5):  # Identity 5x
            for ex in self.identity:
                msgs = ex if isinstance(ex, list) else ex.get("messages", [])
                ids, mask = render_conversation(msgs, self.max_len)
                if len(ids) < 10: continue
                yield ids, mask

def collate_fn(batch):
    """Pad to fixed length with shift for autoregressive targets."""
    max_len = 512
    pad_id = tokenizer.eos_token_id
    B = len(batch)
    pt = torch.full((B, max_len), pad_id, dtype=torch.long)
    pm = torch.zeros(B, max_len, dtype=torch.float)
    for i, (ids, mask) in enumerate(batch):
        L = min(len(ids), max_len)
        pt[i, :L] = torch.tensor(ids[:L], dtype=torch.long)
        pm[i, :L] = torch.tensor(mask[:L], dtype=torch.float)
    # Shift: inputs=tokens[:-1], targets=tokens[1:], target_mask=pm[:, 1:]
    return pt[:, :-1].contiguous(), pt[:, 1:].contiguous(), pm[:, 1:].contiguous()

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
BATCH_SIZE = 12
GRAD_ACCUM = 4
LR = 3e-5
NUM_STEPS = 20000             # Same total data as 30000×8
WARMUP = 500

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

def get_lr(s):
    if s < WARMUP: return LR * (s+1) / WARMUP
    total_opt = NUM_STEPS // GRAD_ACCUM
    p = (s - WARMUP) / max(total_opt - WARMUP, 1)
    return LR * max(0.1, 0.5*(1+math.cos(math.pi*min(p,1))))

dataset = SFTDataset(split="train", max_len=512)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn, num_workers=0)

print(f"\nSFT: batch={BATCH_SIZE}, accum={GRAD_ACCUM}, steps={NUM_STEPS}, seq=512")
print(f"Effective batch: {BATCH_SIZE*GRAD_ACCUM} convos/step")

model.train()
NUM_OPT_STEPS = NUM_STEPS // GRAD_ACCUM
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
    out = model(x, targets=y, target_mask=m)
    loss = out["loss"] / GRAD_ACCUM
    loss.backward()
    
    if (step + 1) % GRAD_ACCUM == 0:
        eff = step // GRAD_ACCUM
        for g in optimizer.param_groups:
            g['lr'] = get_lr(eff)
        optimizer.step()
        optimizer.zero_grad()
        pbar.update(1)
        pbar.set_postfix({'loss': f'{out["loss"].item():.4f}'})
        
        if eff > 0 and eff % 5000 == 0:
            sp = os.path.join(SAVE_DIR, f'sft_step_{eff}.pt')
            torch.save({'step': eff, 'model': model.state_dict(),
                       'wte_weights': model.wte.weight.data.cpu(),
                       'lm_head_weights': model.lm_head.weight.data.cpu()}, sp)
    
    step += 1

pbar.close()
torch.save({'model': model.state_dict()}, os.path.join(SAVE_DIR, 'sft_final.pt'))
print(f"\nDone! Model -> {SAVE_DIR}/sft_final.pt")
