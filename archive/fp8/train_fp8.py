#!/usr/bin/env python3
"""
Training script for FP8 model - RTX 5080 optimized
Uses Transformer Engine for FP8 training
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
    checkpoints = glob.glob('outputs_fp8/checkpoint_step_*.pt')
    if not checkpoints:
        return None
    
    # Extract step numbers and find max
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
    
    # Set output directory based on resume flag
    if resume:
        output_dir = 'outputs_fp8'
        print("Mode: RESUME from existing checkpoints")
    else:
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f'outputs_fp8_{timestamp}'
        print(f"Mode: FRESH training (saving to {output_dir}/)")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Model with Transformer Engine layers
    print("Creating model with TE layers...")
    model = create_model_te(config)
    model = model.to(device)
    model = model.to(torch.bfloat16)  # Base dtype is BF16, FP8 applied via autocast
    
    # Optimizer with higher learning rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay, fused=True)
    
    # Learning rate scheduler (cosine decay with warmup)
    def lr_lambda(step):
        if step < config.warmup_steps:
            return step / config.warmup_steps
        # Cosine decay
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
            print("\nStarting fresh training (resume=False)")
    
    # Data
    print("\nLoading data...")
    dataset = TokenDataset("data/train_tokens.npy", seq_len=512)
    dataloader = DataLoader(
        dataset,
        batch_size=16,  # Same as BF16
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        prefetch_factor=4
    )
    
    # Gradient accumulation
    accumulation_steps = 8  # Same as BF16
    
    # Track losses for plotting
    losses = []
    steps = []
    
    # FP8 recipe - HYBRID format (E4M3 forward, E5M2 backward)
    fp8_recipe = DelayedScaling(fp8_format=Format.HYBRID)
    
    print(f"\nTraining for 1 epoch ({len(dataloader)} steps)...")
    print(f"Starting from step: {start_step}")
    print(f"Batch size: 16 x {accumulation_steps} = 128 effective")
    print(f"Precision: FP8 (HYBRID: E4M3 forward, E5M2 backward)\n")
    
    model.train()
    optimizer.zero_grad()
    
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), initial=start_step)
    
    for batch_idx, batch in pbar:
        # Skip already trained steps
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
            scheduler.step()  # Update learning rate
            optimizer.zero_grad()
        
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
            
            # Update loss curve incrementally
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(10, 6))
            plt.plot(steps, losses)
            plt.xlabel('Steps')
            plt.ylabel('Loss')
            plt.title('Training Loss Curve (FP8 Live)')
            plt.grid(True)
            plt.savefig(f'{output_dir}/loss_curve_live.png', dpi=150)
            plt.close()
            
            # Save loss history incrementally
            import json
            with open(f'{output_dir}/loss_history.json', 'w') as f:
                json.dump({'steps': steps, 'losses': losses}, f)
    
    # Save final model
    torch.save(model.state_dict(), f'{output_dir}/final_model_fp8.pt')
    
    # Save loss history
    import json
    with open(f'{output_dir}/loss_history.json', 'w') as f:
        json.dump({'steps': steps, 'losses': losses}, f)
    
    # Plot loss curve
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(10, 6))
    plt.plot(steps, losses)
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve (FP8)')
    plt.grid(True)
    plt.savefig(f'{output_dir}/loss_curve.png', dpi=150)
    
    print("\n✓ Training complete!")
    print(f"Model saved to: {output_dir}/final_model_fp8.pt")
    print(f"Loss history: {output_dir}/loss_history.json")
    print(f"Loss curve plot: {output_dir}/loss_curve.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train FP8 GPT-2 model with Transformer Engine')
    parser.add_argument('--resume', action='store_true', help='Resume from latest checkpoint')
    args = parser.parse_args()
    
    train(resume=args.resume)
