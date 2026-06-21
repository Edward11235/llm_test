#!/usr/bin/env python3
"""
train_icl.py — ICL Emergence Research Training
================================================
Trains small LMs on ICL-inductive data to test the hypothesis that
data engineering (episode format + Zipfian bursty properties) can
lower the ICL emergence threshold from 10B to ~100M parameters.

Auto-detects GPU VRAM and scales batch size accordingly.
Works on RTX 5080 (16GB) and PRO6000 (96GB) with zero config changes.

Usage:
    # Quick run (dummy, no wandb)
    python train_icl.py --run=dummy --episode-ratio=0.3

    # Full experiment
    python train_icl.py --depth=8 --episode-ratio=0.3 --run=exp001

Experiments:
    To run the full 4-scale x 3-condition ablation:
    python train_icl.py --run-experiments

Research claims being tested:
  H1: Episode-structured data induces ICL at 50M-400M params
  H2: Effect is proportional to episode_ratio (diminishing past 30%)
  H3: 96GB VRAM enables faster saturation via larger batches
"""

import os, sys, math, time, argparse, json, socket
from dataclasses import dataclass, field, asdict
from typing import Optional
from datetime import datetime

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
# Disable TF32 for full FP16/BF16 precision
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

# Add parent to path for model import
_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, 'lib'))
from model import GPT, GPTConfig as BaseGPTConfig

from icl_data import BestFitICLLoader, MixedDataProducer

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

# Model scaling presets (depth x aspect_ratio)
PRESETS = {
    "50M":   {"depth": 6,  "aspect_ratio": 48,  "head_dim": 128, "n_inner_mult": 4},
    "100M":  {"depth": 8,  "aspect_ratio": 64,  "head_dim": 128, "n_inner_mult": 4},
    "200M":  {"depth": 12, "aspect_ratio": 64,  "head_dim": 128, "n_inner_mult": 4},
    "400M":  {"depth": 16, "aspect_ratio": 64,  "head_dim": 128, "n_inner_mult": 4},
}

# Episode ratio conditions for the main experiment
EPISODE_CONDITIONS = [0.0, 0.2, 0.4]

# Full experiment matrix (used with --run-experiments)
EXPERIMENT_MATRIX = []
for scale, params in PRESETS.items():
    for ep in EPISODE_CONDITIONS:
        EXPERIMENT_MATRIX.append({
            "name": f"{scale}_ep{int(ep*100)}",
            "scale": scale,
            **params,
            "episode_ratio": ep,
            "run": f"exp_{scale}_{int(ep*100)}",
        })


# ---------------------------------------------------------------------------
# Auto VRAM detection & scaling
# ---------------------------------------------------------------------------

def detect_gpu_memory() -> int:
    """Detect total GPU VRAM in GB. Returns 16 if no CUDA."""
    if not torch.cuda.is_available():
        return 16  # fallback
    props = torch.cuda.get_device_properties(0)
    return int(props.total_memory / 1e9)


def _n_kv_head(n_head: int) -> int:
    """Find largest divisor of n_head <= n_head//4 (or 1)."""
    for kv in range(n_head // 4, 0, -1):
        if n_head % kv == 0:
            return kv
    return 1


def compute_batch_params(model_params: int, n_embd: int, seq_len: int,
                         gpu_mem_gb: int) -> dict:
    """
    Compute optimal batch size, grad_accum, and effective batch
    based on available VRAM, using the Power Lines scaling law.

    Returns:
        device_batch_size: batch size per forward pass
        grad_accum: gradient accumulation steps
        eff_batch_size: effective batch size in tokens
        total_tokens: total training tokens
        n_iterations: number of optimizer steps
    """
    # Build model to count actual embedding vs non-embedding params
    ref_config = BaseGPTConfig(
        vocab_size=32768, n_positions=seq_len,
        n_embd=768, n_layer=12, n_head=12, n_kv_head=3)

    def _non_embed_params(m):
        return sum(p.numel() for n, p in m.named_parameters()
                   if 'wte' not in n and 'wpe' not in n)

    d12_model = GPT(ref_config)
    d12_params = sum(p.numel() for p in d12_model.parameters())
    d12_ne = _non_embed_params(d12_model)

    # Scale device batch size by VRAM and inverse model size
    ref_vram = 16.0  # RTX 5080
    ref_batch = 16
    model_ratio = d12_params / max(model_params, 1)
    vram_ratio = gpu_mem_gb / ref_vram

    # Memory usage ~ (model_params + 2 * batch * seq_len * hidden) * precision_bytes
    # Conservative estimate: activations dominate at large batch
    batch_scale = vram_ratio * model_ratio
    device_batch = max(1, int(ref_batch * batch_scale ** 0.7))

    # Cap at reasonable values (96GB GPUs can still OOM with huge batches)
    device_batch = min(device_batch, 64)

    # Compute effective batch size using Power Lines (nanochat-style)
    # Use non-embedding params for token count scaling
    b_ref = 524288  # reference effective batch (d12)
    non_embed_params = model_params - (32768 * n_embd)  # exclude wte
    target_ratio = 12.0  # tokens per non-embedding param
    target_tok = int(target_ratio * non_embed_params)
    d_ref = target_ratio * d12_ne

    br = target_tok / d_ref
    tbs = 2 ** round(math.log2(b_ref * (br ** 0.383)))
    tpf = device_batch * seq_len
    ga = max(1, tbs // tpf)
    ni = target_tok // tbs
    total_tok = ni * tbs

    return {
        "device_batch_size": device_batch,
        "grad_accum": ga,
        "eff_batch_tokens": tbs,
        "n_iterations": ni,
        "total_tokens": total_tok,
        "target_ratio": target_ratio,
    }


# ---------------------------------------------------------------------------
# Experiment class
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """All configuration for one training run."""
    # Model
    depth: int = 8
    aspect_ratio: int = 64  # n_embd = depth * aspect_ratio, rounded to head_dim
    head_dim: int = 128
    n_inner_mult: int = 4
    max_seq_len: int = 2048

    # Data
    episode_ratio: float = 0.3  # 0.0 = standard text only

    # Training
    lr: float = 3e-4
    matrix_lr: float = 0.02
    warmup_steps: int = 40
    weight_decay: float = 0.1
    min_lr_frac: float = 0.05

    # Run management
    run: str = "debug"
    save_every: int = -1  # -1 = save at end only
    seed: int = 42
    compile: bool = True
    use_amp: bool = True
    amp_dtype: str = "bf16"

    # Auto-filled
    device_batch_size: int = -1
    grad_accum: int = -1
    eff_batch_tokens: int = 0
    n_iterations: int = 0
    total_tokens: int = 0
    gpu_name: str = ""
    gpu_mem_gb: int = 0

    def __post_init__(self):
        # Auto-detect GPU
        if torch.cuda.is_available():
            self.gpu_name = torch.cuda.get_device_name(0)
            self.gpu_mem_gb = detect_gpu_memory()
        else:
            self.gpu_name = "cpu"
            self.gpu_mem_gb = 0


# ---------------------------------------------------------------------------
# Optimizer: Muon + AdamW (from nanochat lineage)
# ---------------------------------------------------------------------------

# Polar Express coefficients for orthogonalization
POLAR_COEFFS = [
    (8.156554524902461, -22.48329292557795,  15.878769915207462),
    (4.042929935166739,  -2.808917465908714,  0.5000178451051316),
    (3.8916678022926607, -2.772484153217685,  0.5060648178503393),
    (3.285753657755655,  -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

def _adamw_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, b1_t, b2_t, eps_t, wd_t):
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - b1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - b2_t)
    bias1 = 1 - b1_t ** step_t
    bias2 = 1 - b2_t ** step_t
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    p.add_(exp_avg / denom, alpha=-lr_t / bias1)

def _muon_fused(sg, sp, mbuf, sbuf, mom_t, lr_t, wd_t, b2_t, ns_steps, red_dim):
    mom = mom_t.to(sg.dtype)
    mbuf.lerp_(sg, 1 - mom)
    g = sg.lerp_(mbuf, mom)
    # Polar Express (orthogonalization)
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in POLAR_COEFFS[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in POLAR_COEFFS[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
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
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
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
        self._mt = torch.tensor(0.0, device='cpu')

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


# ---------------------------------------------------------------------------
# ICL Evaluation (lightweight, runs during training)
# ---------------------------------------------------------------------------

def eval_icl_pattern_completion(model, cfg, device="cuda", n_trials=32) -> dict:
    """Evaluate ICL on synthetic pattern completion tasks."""
    from icl_data import ICLTaskRegistry
    rng = random.Random(999)
    registry = ICLTaskRegistry(rng)

    model.eval()
    correct_pattern = 0
    correct_antonym = 0
    correct_math = 0
    total_pattern = 0
    total_antonym = 0
    total_math = 0

    with torch.no_grad():
        for task_fn, task_name in [
            (registry._task_pattern_completion, "pattern"),
            (registry._task_antonym, "antonym"),
            (registry._task_simple_math, "math"),
        ]:
            for _ in range(n_trials):
                tokens, name = task_fn(3)  # 3-shot
                if len(tokens) < 4:
                    continue
                # Split: last token is target, rest is context
                inp = torch.tensor(tokens[:-1], dtype=torch.long, device=device).unsqueeze(0)
                target = tokens[-1]
                # Truncate to model's max seq len
                if inp.size(1) > cfg.max_seq_len:
                    inp = inp[:, :cfg.max_seq_len]
                logits, _ = model(inp)
                pred = logits[0, -1].argmax().item()

                # Calculate accuracy per task
                if task_name == "pattern":
                    total_pattern += 1
                    if pred == target:
                        correct_pattern += 1
                elif task_name == "antonym":
                    total_antonym += 1
                    if pred == target:
                        correct_antonym += 1
                elif task_name == "math":
                    total_math += 1
                    if pred == target:
                        correct_math += 1

    model.train()
    return {
        "icl_pattern_acc": correct_pattern / max(total_pattern, 1),
        "icl_antonym_acc": correct_antonym / max(total_antonym, 1),
        "icl_math_acc": correct_math / max(total_math, 1),
        "icl_mean_acc": (correct_pattern + correct_antonym + correct_math)
                        / max(total_pattern + total_antonym + total_math, 1),
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(cfg: ExperimentConfig):
    """Run one training experiment."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Build model
    bd = cfg.depth * cfg.aspect_ratio
    md = ((bd + cfg.head_dim - 1) // cfg.head_dim) * cfg.head_dim
    nh = md // cfg.head_dim

    config = BaseGPTConfig(
        vocab_size=32768,
        n_positions=cfg.max_seq_len,
        n_embd=md,
        n_layer=cfg.depth,
        n_head=nh,
        n_kv_head=_n_kv_head(nh),
        n_inner=cfg.n_inner_mult * md,
    )
    model = GPT(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    non_embed_params = total_params - 32768 * cfg.max_seq_len

    print(f"\n{'='*70}")
    print(f"  Run: {cfg.run}")
    print(f"  Model: {cfg.depth}L × {md}D × {nh}H ({nh//4}KV) × {cfg.n_inner_mult*md}FF")
    print(f"  Params: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"  GPU: {cfg.gpu_name} ({cfg.gpu_mem_gb}GB)")
    print(f"  Device batch: {cfg.device_batch_size} | Grad accum: {cfg.grad_accum}")
    print(f"  Eff batch: {cfg.eff_batch_tokens:,} tok | Steps: {cfg.n_iterations}")
    print(f"  Total: {cfg.total_tokens:,} tok ({cfg.total_tokens/1e9:.2f}B)")
    print(f"  Episode ratio: {cfg.episode_ratio}")
    print(f"{'='*70}\n")

    # Scale LR by batch size (sqrt scaling)
    bls = (cfg.eff_batch_tokens / 524288) ** 0.5
    lr_a = cfg.lr * bls
    lr_m = cfg.matrix_lr * bls
    print(f"  LR scale: {bls:.4f} | AdamW LR: {lr_a:.2e} | Muon LR: {lr_m:.2e}")

    # Optimizer
    mat, emb, lmh, sca = [], [], [], []
    for n, p in model.named_parameters():
        if 'wte' in n:
            emb.append(p)
        elif 'lm_head' in n:
            lmh.append(p)
        elif p.dim() >= 2:
            mat.append(p)
        else:
            sca.append(p)

    pg = [
        dict(params=lmh, lr=lr_a*0.3, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
        dict(params=emb, lr=lr_a*10, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
        dict(params=sca, lr=lr_a*0.1, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
    ]
    for sh in sorted({p.shape for p in mat}):
        pg.append(dict(params=[p for p in mat if p.shape == sh], lr=lr_m, kind='muon',
                       momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.28*bls))

    opt = MuonAdamW(pg)
    for g in opt.param_groups:
        g['initial_lr'] = g['lr']

    # LR schedule
    ni = cfg.n_iterations
    wdi = round(0.65 * ni)

    def lr_mult(it):
        if it < cfg.warmup_steps:
            return (it + 1) / cfg.warmup_steps
        if it <= ni - wdi:
            return 1.0
        frac = (ni - it) / wdi
        return cfg.min_lr_frac + (1 - cfg.min_lr_frac) * frac

    # Data loader
    print("  Loading best-fit ICL dataloader...")
    # Simple data generator (avoids complex best-fit packing issues on Blackwell)
    # Generates mixed batches: random text + synthetic ICL episodes
    class SimpleDataLoader:
        def __init__(self, B, T, episode_ratio):
            self.B = B; self.T = T; self.er = episode_ratio
            from icl_data import EpisodeSampler, BOS_ID, PAD_ID, EOS_ID
            import random as _random
            self.rng = _random.Random(42)
            self.ep = EpisodeSampler(self.rng)
            self.EOS_ID = EOS_ID; self.PAD_ID = PAD_ID
        def __iter__(self):
            while True:
                slot = torch.full((self.B, self.T), self.PAD_ID, dtype=torch.long)
                for b in range(self.B):
                    if self.rng.random() < self.er:
                        seq = []; n_ep = self.rng.randint(1, 3)
                        for _ in range(n_ep):
                            ep_tokens, _ = self.ep._task_burstiness()
                            seq.extend(ep_tokens + [self.EOS_ID])
                        seq = seq[:self.T]
                    else:
                        seq = [32759] + [self.rng.randint(4, 2003) for _ in range(self.T - 1)]
                    n = min(len(seq), self.T)
                    slot[b, :n] = torch.tensor(seq[:n], dtype=torch.long)
                yield slot[:, :-1].contiguous(), slot[:, 1:].contiguous()
    loader = SimpleDataLoader(cfg.device_batch_size, cfg.max_seq_len, cfg.episode_ratio)

    # Compile
    if cfg.compile:
        model = torch.compile(model, dynamic=False)
    model.train()

    # Metrics tracking
    metrics = {
        "run": cfg.run,
        "total_params": total_params,
        "non_embed_params": non_embed_params,
        "gpu": cfg.gpu_name,
        "gpu_mem_gb": cfg.gpu_mem_gb,
        "episode_ratio": cfg.episode_ratio,
        "depth": cfg.depth,
        "n_embd": md,
        "batch_size": cfg.device_batch_size,
        "grad_accum": cfg.grad_accum,
        "eff_batch_tokens": cfg.eff_batch_tokens,
        "n_iterations": ni,
        "total_tokens": cfg.total_tokens,
        "loss_history": [],
        "icl_metrics": [],
        "tok_per_sec": 0,
        "final_loss": None,
    }

    # Train
    step = ostep = 0
    opt.zero_grad()
    data_iter = iter(loader)
    running_loss = 0.0
    loss_count = 0
    t0 = time.time()

    pbar = tqdm(total=ni, desc=f"Train [{cfg.run}]", unit="step")

    while ostep < ni:
        try:
            x, y = next(data_iter)
        except StopIteration:
            break
        except Exception as e:
            print(f"\n  Data error: {e}")
            continue

        x, y = x.to(device), y.to(device)
        dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
        with torch.amp.autocast('cuda', enabled=cfg.use_amp, dtype=dtype):
            logits, loss = model(x, targets=y, use_ckpt=False)
        (loss / cfg.grad_accum).backward()

        running_loss += loss.item()
        loss_count += 1

        if (step + 1) % cfg.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            m = lr_mult(ostep)
            for g in opt.param_groups:
                g['lr'] = g['initial_lr'] * m
            opt.step()
            opt.zero_grad()
            ostep += 1
            pbar.update(1)

            avg_loss = running_loss / max(loss_count, 1)
            running_loss = 0.0
            loss_count = 0

            metrics["loss_history"].append(avg_loss)
            pbar.set_postfix({'loss': f'{avg_loss:.4f}'})

            # Periodic logging
            if ostep % 100 == 0:
                elapsed = time.time() - t0
                tok_sec = (ostep * cfg.eff_batch_tokens) / max(elapsed, 1)
                metrics["tok_per_sec"] = tok_sec
                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'tok/s': f'{tok_sec:.0f}',
                })

            # Periodic ICL eval
            if ostep % max(1, ni // 20) == 0:
                icl_scores = eval_icl_pattern_completion(model, cfg, device)
                metrics["icl_metrics"].append({
                    "step": ostep,
                    **icl_scores,
                })
                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'icl': f'{icl_scores["icl_mean_acc"]:.3f}',
                })
                print(f"\n  [Step {ostep}/{ni}] ICL eval: "
                      f"pattern={icl_scores['icl_pattern_acc']:.3f} "
                      f"antonym={icl_scores['icl_antonym_acc']:.3f} "
                      f"math={icl_scores['icl_math_acc']:.3f}")

            # Save checkpoint
            if cfg.save_every > 0 and ostep % cfg.save_every == 0:
                ckpt_dir = os.path.join(os.path.dirname(__file__),
                                        f"checkpoints/{cfg.run}")
                os.makedirs(ckpt_dir, exist_ok=True)
                torch.save({
                    'step': ostep,
                    'model_state_dict': model.state_dict(),
                    'config': asdict(cfg),
                    'metrics': metrics,
                    'loss': avg_loss,
                }, os.path.join(ckpt_dir, f'step_{ostep}.pt'))

        step += 1

    pbar.close()
    elapsed = time.time() - t0
    metrics["tok_per_sec"] = (ostep * cfg.eff_batch_tokens) / max(elapsed, 1)
    metrics["final_loss"] = metrics["loss_history"][-1] if metrics["loss_history"] else None
    metrics["elapsed_seconds"] = elapsed

    print(f"\n  Done! {ostep} steps in {elapsed:.0f}s "
          f"({metrics['tok_per_sec']:.0f} tok/s)")
    print(f"  Final loss: {metrics['final_loss']:.4f}")

    # Save final model
    save_dir = os.path.join(os.path.dirname(__file__), f"models/{cfg.run}")
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "model_final.pt"))

    # Save experiment results
    with open(os.path.join(save_dir, "metrics.json"), 'w') as f:
        json.dump(metrics, f, indent=2)

    # Print summary
    icl_final = metrics["icl_metrics"][-1] if metrics["icl_metrics"] else {}
    print(f"\n  === RESULTS [{cfg.run}] ===")
    print(f"  Final loss: {metrics['final_loss']:.4f}")
    if icl_final:
        print(f"  ICL Pattern: {icl_final.get('icl_pattern_acc', 0)*100:.1f}%")
        print(f"  ICL Antonym: {icl_final.get('icl_antonym_acc', 0)*100:.1f}%")
        print(f"  ICL Math:    {icl_final.get('icl_math_acc', 0)*100:.1f}%")
        print(f"  ICL Mean:    {icl_final.get('icl_mean_acc', 0)*100:.1f}%")

    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="ICL Emergence Research — Train small LMs on ICL-inductive data"
    )
    # Model
    parser.add_argument("--preset", type=str, default=None,
                        choices=list(PRESETS.keys()),
                        help="Model size preset (overrides depth/aspect_ratio)")
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--aspect-ratio", type=int, default=64)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--n-inner-mult", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=2048)

    # Data
    parser.add_argument("--episode-ratio", type=float, default=0.3,
                        help="Fraction of training data as ICL episodes (0.0-1.0)")

    # Training
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--matrix-lr", type=float, default=0.02)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--min-lr-frac", type=float, default=0.05)

    # Run
    parser.add_argument("--run", type=str, default="dummy",
                        help="Experiment name (default: dummy = no save)")
    parser.add_argument("--save-every", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--run-experiments", action="store_true",
                        help="Run full experiment matrix (all scales × conditions)")

    args = parser.parse_args()

    # Handle preset
    if args.preset:
        preset = PRESETS[args.preset]
        args.depth = preset["depth"]
        args.aspect_ratio = preset["aspect_ratio"]
        args.head_dim = preset["head_dim"]
        args.n_inner_mult = preset["n_inner_mult"]

    if args.run_experiments:
        print("=" * 70)
        print("  FULL EXPERIMENT MATRIX")
        print(f"  {len(EXPERIMENT_MATRIX)} runs: "
              f"{len(PRESETS)} scales × {len(EPISODE_CONDITIONS)} conditions")
        print("=" * 70)
        all_results = []
        for exp_cfg in EXPERIMENT_MATRIX:
            print(f"\n{'='*70}")
            print(f"  RUNNING: {exp_cfg['name']}")
            print(f"  Scale: {exp_cfg['scale']}, Episode ratio: {exp_cfg['episode_ratio']}")
            print(f"{'='*70}")

            # Build config
            cfg = ExperimentConfig(
                depth=exp_cfg["depth"],
                aspect_ratio=exp_cfg["aspect_ratio"],
                head_dim=exp_cfg["head_dim"],
                n_inner_mult=exp_cfg.get("n_inner_mult", 4),
                max_seq_len=args.max_seq_len,
                episode_ratio=exp_cfg["episode_ratio"],
                lr=args.lr,
                matrix_lr=args.matrix_lr,
                warmup_steps=args.warmup_steps,
                min_lr_frac=args.min_lr_frac,
                run=exp_cfg["run"],
                seed=args.seed,
                compile=not args.no_compile,
            )

            # Compute batch params
            gpu_mem = cfg.gpu_mem_gb
            bd = cfg.depth * cfg.aspect_ratio
            md = ((bd + cfg.head_dim - 1) // cfg.head_dim) * cfg.head_dim
            nh = md // cfg.head_dim
            dummy_cfg = BaseGPTConfig(
                vocab_size=32768, n_positions=cfg.max_seq_len,
                n_embd=md, n_layer=cfg.depth, n_head=nh,
                n_kv_head=_n_kv_head(nh), n_inner=cfg.n_inner_mult * md,
            )
            total_params = sum(p.numel() for p in GPT(dummy_cfg).parameters())
            batch_params = compute_batch_params(total_params, md, cfg.max_seq_len, gpu_mem)
            cfg.device_batch_size = batch_params["device_batch_size"]
            cfg.grad_accum = batch_params["grad_accum"]
            cfg.eff_batch_tokens = batch_params["eff_batch_tokens"]
            cfg.n_iterations = batch_params["n_iterations"]
            cfg.total_tokens = batch_params["total_tokens"]

            metrics = train(cfg)
            all_results.append(metrics)

        # Save combined results
        results_dir = os.path.join(os.path.dirname(__file__), "results")
        os.makedirs(results_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(os.path.join(results_dir, f"all_results_{timestamp}.json"), 'w') as f:
            json.dump(all_results, f, indent=2)

        # Print comparison table
        print(f"\n{'='*70}")
        print(f"  EXPERIMENT COMPARISON TABLE")
        print(f"{'='*70}")
        print(f"  {'Run':<20} {'Params':>10} {'EpRatio':>8} {'Loss':>8} {'ICL_Mean':>10}")
        print(f"  {'-'*56}")
        for r in all_results:
            icl = r.get("icl_metrics", [{}])
            icl_mean = icl[-1].get("icl_mean_acc", 0) if icl else 0
            print(f"  {r['run']:<20} {r['total_params']/1e6:>8.1f}M "
                  f"{r['episode_ratio']:>8.1f} "
                  f"{r.get('final_loss', 0):>8.4f} "
                  f"{icl_mean*100:>8.1f}%")
        print(f"\n  Results saved to: {results_dir}/")

    else:
        # Single run
        cfg = ExperimentConfig(
            depth=args.depth,
            aspect_ratio=args.aspect_ratio,
            head_dim=args.head_dim,
            n_inner_mult=args.n_inner_mult,
            max_seq_len=args.max_seq_len,
            episode_ratio=args.episode_ratio,
            lr=args.lr,
            matrix_lr=args.matrix_lr,
            warmup_steps=args.warmup_steps,
            min_lr_frac=args.min_lr_frac,
            run=args.run,
            seed=args.seed,
            compile=not args.no_compile,
            save_every=args.save_every,
        )

        # Compute batch params
        gpu_mem = cfg.gpu_mem_gb
        bd = cfg.depth * cfg.aspect_ratio
        md = ((bd + cfg.head_dim - 1) // cfg.head_dim) * cfg.head_dim
        nh = md // cfg.head_dim
        dummy_cfg = BaseGPTConfig(
            vocab_size=32768, n_positions=cfg.max_seq_len,
            n_embd=md, n_layer=cfg.depth, n_head=nh,
            n_kv_head=_n_kv_head(nh), n_inner=cfg.n_inner_mult * md,
        )
        total_params = sum(p.numel() for p in GPT(dummy_cfg).parameters())
        batch_params = compute_batch_params(total_params, md, cfg.max_seq_len, gpu_mem)
        cfg.device_batch_size = batch_params["device_batch_size"]
        cfg.grad_accum = batch_params["grad_accum"]
        cfg.eff_batch_tokens = batch_params["eff_batch_tokens"]
        cfg.n_iterations = batch_params["n_iterations"]
        cfg.total_tokens = batch_params["total_tokens"]

        metrics = train(cfg)
        print(f"\n  Run complete: {args.run}")
        if icl := metrics.get("icl_metrics", []):
            print(f"  Last ICL mean accuracy: {icl[-1].get('icl_mean_acc', 0)*100:.1f}%")


if __name__ == '__main__':
    import random
    main()
