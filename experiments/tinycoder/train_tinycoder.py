#!/usr/bin/env python3
"""
train_tinycoder.py — Train TinyCoder on synthetic Python code
==============================================================
Usage:
    python train_tinycoder.py --preset=50M --run=tinycoder_v1
    python train_tinycoder.py --preset=50M --run=debug
"""
import os, sys, math, time, argparse, json, random
from datetime import datetime

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, 'experiments', 'tinycoder'))
from model import TinyCoder, configs as PRESET_CONFIGS
from tokenizer import TinyCoderTokenizer
from data import CodeGenerator, check_syntax


# ---------------------------------------------------------------------------
# Data: Synthetic Python code dataset
# ---------------------------------------------------------------------------
class CodeDataset:
    """On-the-fly Python code generation and tokenization."""
    def __init__(self, tokenizer, batch_size, seq_len, split='train', num_epochs=10):
        self.tokenizer = tokenizer
        self.B = batch_size
        self.T = seq_len
        self.num_epochs = num_epochs
        self.generator = CodeGenerator()
        self.total_examples = 50000 if split == 'train' else 500
        
    def __len__(self):
        return self.total_examples

    def get_batch(self):
        """Generate and tokenize one batch of Python code."""
        x_batch, y_batch = [], []
        for _ in range(self.B):
            # Generate a code snippet
            snippet = self.generator.generate()
            code = snippet.code
            
            # Tokenize
            ids = self.tokenizer.encode(code, add_bos=True)
            
            # Truncate or pad to T+1
            if len(ids) > self.T + 1:
                ids = ids[:self.T + 1]
            elif len(ids) < self.T + 1:
                ids = ids + [self.tokenizer.pad_id] * (self.T + 1 - len(ids))
            
            x = torch.tensor(ids[:self.T], dtype=torch.long)
            y = torch.tensor(ids[1:self.T + 1], dtype=torch.long)
            x_batch.append(x)
            y_batch.append(y)
        
        return torch.stack(x_batch), torch.stack(y_batch)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def eval_syntax(model, tokenizer, device, num_samples=50):
    """Generate code and check if it parses."""
    model.eval()
    gen = CodeGenerator()
    valid = 0
    total = 0
    
    for _ in range(num_samples):
        snippet = gen.generate()
        # Get the prefix (first 30% of tokens)
        ids = tokenizer.encode(snippet.code, add_bos=True)
        prefix_len = max(4, len(ids) // 3)
        prefix = ids[:prefix_len]
        
        if len(prefix) == 0:
            continue
        
        inp = torch.tensor([prefix], dtype=torch.long, device=device)
        with torch.no_grad():
            generated = model.generate(inp, max_new=min(50, len(ids) - prefix_len + 10), temp=0.5)
        
        generated_text = tokenizer.decode(generated[0].tolist())
        # Check syntax on the generated part
        try:
            clean = generated_text.replace('<|fim_prefix|>', '').replace('<|fim_middle|>', '').replace('<|fim_suffix|>', '')
            compile(clean, '<test>', 'exec')
            valid += 1
        except SyntaxError:
            pass
        total += 1
    
    model.train()
    return valid / max(total, 1) * 100


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gpu_name = torch.cuda.get_device_name(0) if device == 'cuda' else 'N/A'
    print(f"Device: {device} ({gpu_name})")

    # Tokenizer
    print("Loading tokenizer...")
    tokenizer = TinyCoderTokenizer()
    print(f"  Vocab: {tokenizer.vocab_size}")

    # Model
    cfg = PRESET_CONFIGS[args.preset]
    cfg.vocab_size = tokenizer.vocab_size  # sync with tokenizer
    torch.set_float32_matmul_precision('high')
    
    print(f"Building TinyCoder-{args.preset}...")
    model = TinyCoder(cfg).to(device)
    
    total = sum(p.numel() for p in model.parameters())
    ne = model.non_embedding_params
    print(f"  Total params: {total/1e6:.1f}M")
    print(f"  Non-embedding: {ne/1e6:.1f}M")
    
    if args.compile:
        model = torch.compile(model, dynamic=False)
        print(f"  Compiled: yes")
    
    # Force batch size
    batch_size = args.batch if args.batch else 16
    seq_len = cfg.n_positions
    
    # Compute total steps
    tokens_per_step = batch_size * seq_len
    target_tokens = int(12 * ne)  # Chinchilla ratio, or less for code
    if args.fast:
        target_tokens = int(2 * ne)  # Quick training: 2 tok/param
    n_iterations = max(10, target_tokens // tokens_per_step)
    
    print(f"\nTraining config:")
    print(f"  Batch: {batch_size} × {seq_len} = {tokens_per_step:,} tok/step")
    print(f"  Target tokens: {target_tokens:,} ({target_tokens/1e6:.0f}M)")
    print(f"  Steps: {n_iterations}")
    
    if args.run == "debug":
        n_iterations = 20
        print(f"  [DEBUG MODE: {n_iterations} steps]")
    
    # Data
    dataset = CodeDataset(tokenizer, batch_size, seq_len, 'train')
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    
    # LR schedule
    warmup = max(1, n_iterations // 20)
    
    # Output
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.preset}_{args.run}_{timestamp}" if args.run != "debug" else "debug"
    out_dir = os.path.join(_PROJ, 'experiments', 'tinycoder', 'runs', run_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\nOutput: {out_dir}")
    
    # Train
    best_loss = float('inf')
    loss_history = []
    syntax_history = []
    pbar = tqdm(total=n_iterations, desc=f"TinyCoder-{args.preset}")
    
    model.train()
    for step in range(n_iterations):
        # Cosine LR
        lr_frac = min(1.0, (step + 1) / warmup) if step < warmup else \
                  0.1 + 0.9 * (1 + math.cos(math.pi * (step - warmup) / (n_iterations - warmup))) / 2
        for g in optimizer.param_groups:
            g['lr'] = args.lr * lr_frac
        
        x, y = dataset.get_batch()
        x, y = x.to(device), y.to(device)
        
        logits, loss = model(x, targets=y)
        loss_val = loss.item()
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        
        loss_history.append(loss_val)
        if loss_val < best_loss:
            best_loss = loss_val
        
        pbar.update(1)
        pbar.set_postfix({'loss': f'{loss_val:.4f}', 'best': f'{best_loss:.4f}'})
        
        # Periodic syntax eval
        if args.eval_every > 0 and (step + 1) % args.eval_every == 0 and args.run != "debug":
            syn = eval_syntax(model, tokenizer, device, 20)
            syntax_history.append((step, syn))
            print(f"\n  Step {step+1}: syntax accuracy = {syn:.1f}%")
    
    pbar.close()
    
    # Final syntax eval
    syn = eval_syntax(model, tokenizer, device, 50)
    print(f"\nFinal syntax accuracy: {syn:.1f}%")
    
    # Save
    if args.run != "debug":
        torch.save({
            'step': n_iterations, 'model': model.state_dict(),
            'loss': best_loss, 'config': cfg.__dict__,
            'syntax_accuracy': syn, 'loss_history': loss_history,
        }, os.path.join(out_dir, 'final.pt'))
        torch.save(model.state_dict(), os.path.join(out_dir, 'model.pt'))
        print(f"Saved: {out_dir}/final.pt")
    
    # Generate sample
    print(f"\nSample generation:")
    gen = CodeGenerator()
    snippet = gen.generate()
    prompt = snippet.code[:50]
    ids = tokenizer.encode(prompt, add_bos=True)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(inp, max_new=80, temp=0.5)
    print(f"  Prompt: {prompt}")
    print(f"  Generated: {tokenizer.decode(out[0].tolist())}")
    
    print(f"\nDone! Best loss: {best_loss:.4f}")
    return best_loss


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', default='50M', choices=list(PRESET_CONFIGS.keys()))
    parser.add_argument('--run', default='debug')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--compile', action='store_true', default=False)
    parser.add_argument('--fast', action='store_true', default=True, help='Train 2 tok/param instead of 12')
    parser.add_argument('--eval-every', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    train(args)
