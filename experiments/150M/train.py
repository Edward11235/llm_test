#!/usr/bin/env python3
"""
Pretrain 150M model on ClimbMix data (nanochat's dataset).
Usage: python train.py
"""
import os, sys, math, time
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import GPT, GPTConfig
from data import ParquetIterable, collate_fn

def main():
    # Config
    BATCH_SIZE = 4
    GRAD_ACCUM = 8
    LEARNING_RATE = 3e-4
    MIN_LR_FRAC = 0.1
    WARMUP_STEPS = 200
    MAX_SEQ_LEN = 1024
    TOTAL_EPOCHS = 5
    SAVE_EVERY = 1000
    LOG_EVERY = 50

    MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
    SAVE_DIR = os.path.join(MODEL_DIR, "checkpoints")
    os.makedirs(SAVE_DIR, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Build model
    config = GPTConfig(vocab_size=32768, n_positions=MAX_SEQ_LEN)
    model = GPT(config).to(device)
    print(f"Model: {model.param_count()/1e6:.1f}M parameters")

    model = torch.compile(model, dynamic=False)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.1,
    )

    # Data
    dataset = ParquetIterable(split="train", max_seq_len=MAX_SEQ_LEN, epoch_mult=TOTAL_EPOCHS)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE,
        collate_fn=lambda b: collate_fn(b, MAX_SEQ_LEN, pad_id=32759),
        num_workers=0, pin_memory=(device == "cuda"),
    )

    opt_steps_per_epoch = 677888 // (BATCH_SIZE * GRAD_ACCUM)
    total_opt_steps = opt_steps_per_epoch * TOTAL_EPOCHS
    print(f"Estimated optimizer steps: ~{total_opt_steps}")
    print(f"Eff batch: {BATCH_SIZE * GRAD_ACCUM} seqs | Seq len: {MAX_SEQ_LEN}")
    print(f"Total tokens: ~{total_opt_steps * BATCH_SIZE * GRAD_ACCUM * MAX_SEQ_LEN / 1e9:.2f}B")

    def get_lr(it):
        if it < WARMUP_STEPS:
            return LEARNING_RATE * (it + 1) / WARMUP_STEPS
        p = (it - WARMUP_STEPS) / max(total_opt_steps - WARMUP_STEPS, 1)
        return LEARNING_RATE * (MIN_LR_FRAC + 0.5 * (1 - MIN_LR_FRAC) * (1 + math.cos(math.pi * min(p, 1))))

    use_amp = (device == "cuda")

    pbar = tqdm(total=total_opt_steps, desc="Pretrain", unit="opt_step")
    step = 0
    opt_step = 0
    optimizer.zero_grad()
    data_iter = iter(loader)
    running_loss = 0.0
    loss_count = 0
    best_loss = float('inf')
    start_time = time.time()

    while opt_step < total_opt_steps:
        try:
            x, y = next(data_iter)
        except StopIteration:
            break
        except Exception as e:
            print(f"Data error: {e}")
            continue

        x, y = x.to(device), y.to(device)

        with torch.amp.autocast('cuda', enabled=use_amp, dtype=torch.bfloat16):
            logits, loss = model(x, targets=y, use_ckpt=True)
        (loss / GRAD_ACCUM).backward()

        running_loss += loss.item()
        loss_count += 1

        if (step + 1) % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr = get_lr(opt_step)
            for g in optimizer.param_groups:
                g['lr'] = lr
            optimizer.step()
            optimizer.zero_grad()
            opt_step += 1

            avg_loss = running_loss / max(loss_count, 1)
            running_loss = 0.0
            loss_count = 0

            pbar.update(1)
            pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'lr': f'{lr:.2e}'})

            if opt_step % LOG_EVERY == 0:
                elapsed = time.time() - start_time
                tok_sec = (opt_step * BATCH_SIZE * GRAD_ACCUM * MAX_SEQ_LEN) / max(elapsed, 1)
                pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'lr': f'{lr:.2e}', 'tok/s': f'{tok_sec:.0f}'})

            if opt_step % SAVE_EVERY == 0:
                ckpt = os.path.join(SAVE_DIR, f'model_step_{opt_step}.pt')
                torch.save({
                    'step': opt_step, 'model_state_dict': model.state_dict(),
                    'loss': avg_loss,
                }, ckpt)
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    torch.save(model.state_dict(), os.path.join(SAVE_DIR, 'model_best.pt'))
                print(f"\nSaved: {ckpt} (loss={avg_loss:.4f})")

        step += 1

    pbar.close()
    final = os.path.join(SAVE_DIR, 'model_final_bare.pt')
    torch.save(model.state_dict(), final)
    print(f"\nDone! -> {final}")
    print(f"Steps: {opt_step} | Time: {time.time() - start_time:.0f}s")

if __name__ == '__main__':
    main()
