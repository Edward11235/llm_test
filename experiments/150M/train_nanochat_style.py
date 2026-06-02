#!/usr/bin/env python3
"""
Nanochat-style training for our custom model.
Self-contained: no nanochat imports needed.

Usage:
    python train_nanochat_style.py --depth=8 --device-batch-size=16 --run=dummy
"""
import os, sys, math, time, argparse, pickle
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm
import pyarrow.parquet as pq

from model import GPT, GPTConfig

###############################################################################
# Best-fit dataloader (nanochat's algorithm — zero padding waste)
###############################################################################

TOKENIZER_PATH = os.path.expanduser("~/.cache/nanochat/tokenizer/tokenizer.pkl")
DATA_DIR = os.path.expanduser("~/.cache/nanochat/base_data_climbmix")
BOS_ID = 32759

class BestFitDataLoader:
    """Batch docs into rows with best-fit packing. No padding waste ~ 35% crop."""

    def __init__(self, batch_size, seq_len, split="train", buffer_size=1000):
        self.B = batch_size
        self.T = seq_len
        self.row_cap = seq_len + 1
        self.split = split
        self.buffer_size = buffer_size

        with open(TOKENIZER_PATH, 'rb') as f:
            self.enc = pickle.load(f)

        files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith('.parquet'))
        if split == "train":
            self.shards = [os.path.join(DATA_DIR, f) for f in files if not f.endswith('06542.parquet')]
        else:
            self.shards = [os.path.join(DATA_DIR, f) for f in files if f.endswith('06542.parquet')]

        self.pq_idx = 0
        self.rg_idx = 0
        self._open_next()

    def _open_next(self):
        if self.pq_idx >= len(self.shards):
            self.pq_idx = 0
        self.pf = pq.ParquetFile(self.shards[self.pq_idx])
        self.rg_idx = 0

    def _refill(self, buf):
        while len(buf) < self.buffer_size:
            if self.rg_idx >= self.pf.num_row_groups:
                self.pq_idx += 1
                if self.pq_idx >= len(self.shards):
                    return False
                self.pf = pq.ParquetFile(self.shards[self.pq_idx])
                self.rg_idx = 0
            rg = self.pf.read_row_group(self.rg_idx)
            self.rg_idx += 1
            for text in rg.column('text').to_pylist():
                tok = self.enc.encode_ordinary(text)
                if len(tok) >= 1:
                    buf.append([BOS_ID] + tok)
        return True

    def __iter__(self):
        buf, buf2 = [], []
        slot = torch.empty(self.B * self.row_cap, dtype=torch.long)
        while self._refill(buf):
            buf2.clear()
            for row in range(self.B):
                pos = 0
                while pos < self.row_cap:
                    rem = self.row_cap - pos
                    bi, bl = -1, 0
                    for i, d in enumerate(buf):
                        dl = len(d)
                        if dl <= rem and dl > bl:
                            bi, bl = i, dl
                    if bi >= 0:
                        doc = buf.pop(bi)
                        slot[row * self.row_cap + pos: row * self.row_cap + pos + bl] = torch.tensor(doc, dtype=torch.long)
                        pos += bl
                    else:
                        si = min(range(len(buf)), key=lambda i: len(buf[i]))
                        doc = buf.pop(si)
                        slot[row * self.row_cap + pos: row * self.row_cap + pos + rem] = torch.tensor(doc[:rem], dtype=torch.long)
                        pos += rem
            inp = slot[:self.B * self.T].view(self.B, self.T)
            tgt = slot[self.B:].view(self.B, self.T)
            yield inp, tgt

###############################################################################
# Muon optimizer (from nanochat/modded-nanogpt lineage)
###############################################################################

POLAR_COEFFS = [
    (8.156554524902461, -22.48329292557795,  15.878769915207462),
    (4.042929935166739,  -2.808917465908714,  0.5000178451051316),
    (3.8916678022926607, -2.772484153217685,  0.5060648178503393),
    (3.285753657755655,  -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

@torch.compile(dynamic=False, fullgraph=True)
def _adamw_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, b1_t, b2_t, eps_t, wd_t):
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - b1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - b2_t)
    bias1 = 1 - b1_t ** step_t
    bias2 = 1 - b2_t ** step_t
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    p.add_(exp_avg / denom, alpha=-lr_t / bias1)

@torch.compile(dynamic=False, fullgraph=True)
def _muon_fused(sg, sp, mbuf, sbuf, mom_t, lr_t, wd_t, b2_t, ns_steps, red_dim):
    mom = mom_t.to(sg.dtype)
    mbuf.lerp_(sg, 1 - mom)
    g = sg.lerp_(mbuf, mom)
    # Polar Express (orthogonalization)
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in POLAR_COEFFS[:ns_steps]:
            A = X.mT @ X; B = b * A + c @ (A @ A); X = a * X + X @ B
    else:
        for a, b, c in POLAR_COEFFS[:ns_steps]:
            A = X @ X.mT; B = b * A + c @ (A @ A); X = a * X + B @ X
    g = X
    # Variance reduction
    b2 = b2_t.to(g.dtype)
    vm = g.float().square().mean(dim=red_dim, keepdim=True)
    rd_sz = g.size(red_dim)
    vns = (vm.sum(dim=(-2, -1), keepdim=True) * rd_sz).sqrt()
    sbuf.lerp_(vm.to(dtype=sbuf.dtype), 1 - b2)
    ss = sbuf.clamp_min(1e-10).rsqrt()
    sss = (vm * rd_sz) * ss.float().square()
    vnn = sss.sum(dim=(-2, -1), keepdim=True).sqrt()
    fs = ss * (vns / vnn.clamp_min(1e-10))
    g = g * fs.to(g.dtype)
    # Cautious weight decay + update
    lr = lr_t.to(g.dtype); wd = wd_t.to(g.dtype)
    sp.sub_(lr * g + lr * wd * sp * ((g * sp) >= 0))

class MuonAdamW(torch.optim.Optimizer):
    """Combined Muon (2D weights) + AdamW (rest) optimizer."""

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._at = torch.tensor(0.0, device='cpu')
        self._lt = torch.tensor(0.0, device='cpu')
        self._b1 = torch.tensor(0.0, device='cpu')
        self._b2 = torch.tensor(0.0, device='cpu')
        self._ep = torch.tensor(0.0, device='cpu')
        self._wd = torch.tensor(0.0, device='cpu')
        self._mt = torch.tensor(0.0, device='cpu')  # muon momentum

    def _step_adamw(self, group):
        for p in group['params']:
            if p.grad is None: continue
            s = self.state[p]
            if not s:
                s['step'] = 0
                s['exp_avg'] = torch.zeros_like(p)
                s['exp_avg_sq'] = torch.zeros_like(p)
            s['step'] += 1
            self._at.fill_(s['step']); self._lt.fill_(group['lr'])
            self._b1.fill_(group['betas'][0]); self._b2.fill_(group['betas'][1])
            self._ep.fill_(group['eps']); self._wd.fill_(group['weight_decay'])
            _adamw_fused(p, p.grad, s['exp_avg'], s['exp_avg_sq'],
                         self._at, self._lt, self._b1, self._b2, self._ep, self._wd)

    def _step_muon(self, group):
        params = group['params']
        if not params: return
        p = params[0]; s = self.state[p]
        shape, dtype = p.shape, p.dtype
        n = len(params)
        if 'mbuf' not in s:
            s['mbuf'] = torch.zeros(n, *shape, dtype=dtype, device=p.device)
        if 'sbuf' not in s:
            sshape = (n, shape[-2], 1) if shape[-2] >= shape[-1] else (n, 1, shape[-1])
            s['sbuf'] = torch.zeros(sshape, dtype=dtype, device=p.device)
        rd = -1 if shape[-2] >= shape[-1] else -2
        sg = torch.stack([p.grad for p in params])
        sp = torch.stack(params)
        self._mt.fill_(group['momentum'])
        self._b2.fill_(group.get('beta2', 0.9))
        self._lt.fill_(group['lr'] * max(1.0, shape[-2] / shape[-1])**0.5)
        self._wd.fill_(group['weight_decay'])
        _muon_fused(sg, sp, s['mbuf'], s['sbuf'],
                    self._mt, self._lt, self._wd, self._b2,
                    group.get('ns_steps', 5), rd)
        torch._foreach_copy_(params, list(sp.unbind(0)))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            if g.get('kind') == 'muon':
                self._step_muon(g)
            else:
                self._step_adamw(g)

###############################################################################
# CLI
###############################################################################

parser = argparse.ArgumentParser(description="Nanochat-style training for our model")
parser.add_argument("--depth", type=int, default=8)
parser.add_argument("--aspect-ratio", type=int, default=64)
parser.add_argument("--head-dim", type=int, default=128)
parser.add_argument("--device-batch-size", type=int, default=16)
parser.add_argument("--max-seq-len", type=int, default=2048)
parser.add_argument("--target-ratio", type=float, default=12)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--matrix-lr", type=float, default=0.02)
parser.add_argument("--warmup-steps", type=int, default=40)
parser.add_argument("--run", type=str, default="dummy")
parser.add_argument("--save-every", type=int, default=-1)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Model
bd = args.depth * args.aspect_ratio
md = ((bd + args.head_dim - 1) // args.head_dim) * args.head_dim
nh = md // args.head_dim
config = GPTConfig(vocab_size=32768, n_positions=args.max_seq_len, n_embd=md,
                   n_layer=args.depth, n_head=nh, n_kv_head=max(1, nh//4), n_inner=4*md)
print(f"Config: {args.depth}L {md}D {nh}H ({nh//4}KV) {4*md}inner")
model = GPT(config).to(device)
tp = sum(p.numel() for p in model.parameters())
print(f"Parameters: {tp:,} ({tp/1e6:.1f}M)")

def scaling_params(m):
    return sum(p.numel() for n, p in m.named_parameters() if 'wte' not in n and 'wpe' not in n)

ns = scaling_params(model)
target_tok = int(args.target_ratio * ns)

# Scale batch size from d12 reference via Power Lines
d12_md = ((12*64 + 128 - 1)//128)*128
d12_c = GPTConfig(vocab_size=32768, n_positions=args.max_seq_len, n_embd=d12_md,
                  n_layer=12, n_head=d12_md//128, n_kv_head=max(1, d12_md//128//4))
d12_ns = scaling_params(GPT(d12_c))
d_ref = args.target_ratio * d12_ns
b_ref = 524288
br = target_tok / d_ref
tbs = 2 ** round(math.log2(b_ref * (br ** 0.383)))
tpf = args.device_batch_size * args.max_seq_len
ga = tbs // tpf
ni = target_tok // tbs
tt = ni * tbs
print(f"Steps: {ni:,} | grad_accum: {ga} | eff batch: {tbs:,} tok")
print(f"Total: {tt:,} tok ({tt/1e9:.2f}B) | ratio: {tt/ns:.1f}")

bls = (tbs / b_ref) ** 0.5
lr_a = args.lr * bls
lr_m = args.matrix_lr * bls
print(f"LR scale: {bls:.4f} | AdamW LR: {lr_a:.2e} | Muon LR: {lr_m:.2e}")

# Optimizer
mat, emb, lmh, sca = [], [], [], []
for n, p in model.named_parameters():
    if 'wte' in n: emb.append(p)
    elif 'lm_head' in n: lmh.append(p)
    elif p.dim() >= 2: mat.append(p)
    else: sca.append(p)

pg = [
    dict(params=lmh, lr=lr_a*0.3, betas=(0.8,0.96), eps=1e-10, weight_decay=0.01),
    dict(params=emb, lr=lr_a*10, betas=(0.8,0.995), eps=1e-10, weight_decay=0.001),
    dict(params=sca, lr=lr_a*0.1, betas=(0.8,0.95), eps=1e-10, weight_decay=0.0),
]
for sh in sorted({p.shape for p in mat}):
    pg.append(dict(params=[p for p in mat if p.shape == sh], lr=lr_m, kind='muon',
                   momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.28*bls))

opt = MuonAdamW(pg)
for g in opt.param_groups: g['initial_lr'] = g['lr']

# LR schedule
wdi = round(0.65 * ni)
def lr_mult(it):
    if it < args.warmup_steps: return (it+1)/args.warmup_steps
    if it <= ni - wdi: return 1.0
    return (ni - it)/wdi + (1 - (ni - it)/wdi) * 0.05

# Data
print("\nLoading best-fit dataloader...")
loader = BestFitDataLoader(args.device_batch_size, args.max_seq_len)

model = torch.compile(model, dynamic=False)
model.train()

# Train
step = ostep = 0; opt.zero_grad()
data_iter = iter(loader)
rl = 0.0; lc = 0; t0 = time.time()

pbar = tqdm(total=ni, desc="Train", unit="step")
while ostep < ni:
    try: x, y = next(data_iter)
    except StopIteration: break
    x, y = x.to(device), y.to(device)
    with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
        logits, loss = model(x, targets=y, use_ckpt=False)
    (loss / ga).backward()
    rl += loss.item(); lc += 1
    if (step + 1) % ga == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        m = lr_mult(ostep)
        for g in opt.param_groups: g['lr'] = g['initial_lr'] * m
        opt.step(); opt.zero_grad(); ostep += 1
        pbar.update(1)
        avg = rl / max(lc, 1); rl = 0; lc = 0
        pbar.set_postfix({'loss': f'{avg:.4f}'})
        if ostep % 100 == 0:
            ts = (ostep * tbs) / max(time.time() - t0, 1)
            pbar.set_postfix({'loss': f'{avg:.4f}', 'tok/s': f'{ts:.0f}'})
        if args.save_every > 0 and ostep % args.save_every == 0:
            d = os.path.join(os.path.dirname(__file__), 'checkpoints')
            os.makedirs(d, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(d, f'model_step_{ostep}.pt'))
    step += 1

pbar.close()
elapsed = time.time() - t0
print(f"\nDone! {ostep} steps in {elapsed:.0f}s ({ostep*tbs/elapsed:.0f} tok/s)")
d = os.path.join(os.path.dirname(__file__), 'checkpoints')
os.makedirs(d, exist_ok=True)
torch.save(model.state_dict(), os.path.join(d, 'model_final.pt'))
print(f"Saved: {d}/model_final.pt")
