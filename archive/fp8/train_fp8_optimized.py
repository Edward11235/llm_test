#!/usr/bin/env python3
"""
Optimized FP8 training script - RTX 5080 maximized performance
All speed optimizations enabled
"""

import torch
import numpy as np
import math
import argparse
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
import sys
import os
import glob
sys.path.append('src')
from model_te import create_model_te
from config import Config
from tqdm import tqdm
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling, Format

class TokenDataset(Dataset):
    def __init__(self, tokens_path, seq_len=512):
        print(f"Loading tokens from {tokens_path}...")
        self.tokens = np.load(tokens_path)
        self.seq_len = seq_len
        print(f"Loaded {len(self.tokens):,} tokens")

    def __len__(self):
        return len(self.tokens) // self.seq_len

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        chunk = self.tokens[start:end]
        return {
            'input_ids': torch.tensor(chunk[:-1], dtype=torch.long),
            'labels': torch.tensor(chunk[1:], dtype=torch.long)
        }

def find_latest_checkpoint():
    """Find the latest checkpoint file"""
    checkpoints = glob.glob('outputs_fp8_optimized/checkpoint_step_*.pt')
    if not checkpoints:
        return None
    
    steps = []
    for ckpt in checkpoints:
        try:
            step = int(ckpt.split('checkpoint_step_')[1].split('.pt')[0])
            steps.append((step, ckpt))
        except:
            continue
    
    if not steps:
        return None
    
    steps.sort(reverse=True)
    return steps[0][1]

def train(resume=False):
    config = Config
    device = torch.device("cuda")
    print(f"Using device: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")
    
    # Set output directory
    if resume:
        output_dir = 'outputs_fp8_optimized'
        print("Mode: RESUME from existing checkpoints")
    else:
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f'outputs_fp8_optimized_{timestamp}'
        print(f"Mode: FRESH training (saving to {output_dir}/)")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Model with Transformer Engine layers
    print("Creating model with TE layers...")
    model = create_model_te(config)
    model = model.to(device)
    model = model.to(torch.bfloat16)
    
    # OPTIMIZATION 1: torch.compile for faster execution
    print("Compiling model with torch.compile...")
    model = torch.compile(model, mode="default", fullgraph=False, dynamic=True)
    
    # Optimizer with fused kernels
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        fused=True  # OPTIMIZATION 2: Fused AdamW
    )
    
    # Learning rate scheduler
    def lr_lambda(step):
        if step < config.warmup_steps:
            return step / config.warmup_steps
        progress = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
        return config.min_lr / config.learning_rate + (1 - config.min_lr / config.learning_rate) * 0.5 * (1 + math.cos(math.pi * progress))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Check for existing checkpoint
    start_step = 0
    checkpoint_path = find_latest_checkpoint()
    
    if resume and checkpoint_path:
        print(f"\nFound checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_step = checkpoint['step']
        print(f"Resuming from step {start_step}")
    else:
        if resume:
            print("\nNo checkpoint found, starting from scratch")
        else:
            print("\nStarting fresh training")
    
    # Data
    print("\nLoading data...")
    dataset = TokenDataset("data/train_tokens.npy", seq_len=512)
    
    # OPTIMIZATION 3: Increased batch size (32 instead of 16)
    # OPTIMIZATION 4: More workers (16 instead of 8)
    dataloader = DataLoader(
        dataset,
        batch_size=32,  # DOUBLED from 16
        shuffle=True,
        num_workers=16,  # DOUBLED from 8
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True  # OPTIMIZATION 5: Keep workers alive
    )
    
    # OPTIMIZATION 6: Reduced gradient accumulation (4 instead of 8)
    # Same effective batch size: 32 × 4 = 128
    accumulation_steps = 4
    
    # Track losses
    losses = []
    steps = []
    
    # FP8 recipe - HYBRID format
    fp8_recipe = DelayedScaling(fp8_format=Format.HYBRID)
    
    print(f"\n{'='*60}")
    print(f"OPTIMIZED FP8 TRAINING")
    print(f"{'='*60}")
    print(f"Training for 1 epoch ({len(dataloader)} steps)")
    print(f"Starting from step: {start_step}")
    print(f"Batch size: 32 × 4 = 128 effective (DOUBLED)")
    print(f"Workers: 16 (DOUBLED)")
    print(f"Precision: FP8 HYBRID (E4M3 forward, E5M2 backward)")
    print(f"torch.compile: ENABLED (reduce-overhead mode)")
    print(f"Fused AdamW: ENABLED")
    print(f"Persistent workers: ENABLED")
    print(f"{'='*60}\n")
    
    model.train()
    optimizer.zero_grad(set_to_none=True)  # OPTIMIZATION 7: More efficient zeroing
    
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), initial=start_step)
    
    for batch_idx, batch in pbar:
        if batch_idx < start_step:
            continue
        
        input_ids = batch['input_ids'].to(device, non_blocking=True)
        labels = batch['labels'].to(device, non_blocking=True)
        
        # Forward with FP8 autocast
        with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe):
            outputs = model(input_ids, labels=labels)
            loss = outputs['loss'] / accumulation_steps
        
        # Backward
        loss.backward()
        
        # Update every accumulation_steps
        if (batch_idx + 1) % accumulation_steps == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        
        pbar.set_postfix({
            'loss': f'{loss.item() * accumulation_steps:.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.6f}',
            'it/s': f'{pbar.format_dict.get("rate", 0) or 0:.1f}'
        })
        
        # Track loss every 100 steps
        if (batch_idx + 1) % 100 == 0:
            losses.append(loss.item() * accumulation_steps)
            steps.append(batch_idx + 1)
        
        # Save checkpoint every 5000 steps
        if (batch_idx + 1) % 5000 == 0:
            torch.save({
                'step': batch_idx + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': loss.item() * accumulation_steps
            }, f'{output_dir}/checkpoint_step_{batch_idx+1}.pt')
            print(f"\nSaved checkpoint at step {batch_idx+1}")
            
            # Update loss curve
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(10, 6))
            plt.plot(steps, losses)
            plt.xlabel('Steps')
            plt.ylabel('Loss')
            plt.title('Training Loss Curve (FP8 Optimized)')
            plt.grid(True)
            plt.savefig(f'{output_dir}/loss_curve_live.png', dpi=150)
            plt.close()
            
            import json
            with open(f'{output_dir}/loss_history.json', 'w') as f:
                json.dump({'steps': steps, 'losses': losses}, f)
    
    # Save final model
    torch.save(model.state_dict(), f'{output_dir}/final_model_fp8_optimized.pt')
    
    import json
    with open(f'{output_dir}/loss_history.json', 'w') as f:
        json.dump({'steps': steps, 'losses': losses}, f)
    
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(10, 6))
    plt.plot(steps, losses)
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve (FP8 Optimized)')
    plt.grid(True)
    plt.savefig(f'{output_dir}/loss_curve.png', dpi=150)
    
    print("\n✓ Training complete!")
    print(f"Model saved to: {output_dir}/final_model_fp8_optimized.pt")
    print(f"Loss history: {output_dir}/loss_history.json")
    print(f"Loss curve: {output_dir}/loss_curve.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Optimized FP8 training')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    args = parser.parse_args()
    
    train(resume=args.resume)