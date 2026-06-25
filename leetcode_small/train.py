#!/usr/bin/env python3
"""
leetcode_small/train.py — Train a ~50M GPT model on LeetCode-style Python code.

Pipeline:
  1. Normalize variable names in all solutions using the 512-token tokenizer
  2. Train on next-token prediction (code completion)
  3. Periodically evaluate on held-out problems
  4. Optional: fine-tune with Python interpreter execution feedback
"""

import os, sys, math, time, random, json, argparse
from typing import List, Tuple

import torch
import torch.nn.functional as F
import numpy as np

# Add parent for leetcode_data imports
_LEET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'experiments', 'leetcodeformer')
if _LEET_DIR not in sys.path:
    sys.path.insert(0, _LEET_DIR)

# Ensure local directory is FIRST (must be after leet_dir to override model.py)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR in sys.path:
    sys.path.remove(_SCRIPT_DIR)
sys.path.insert(0, _SCRIPT_DIR)

from model import make_model, GPTConfig
from tokenizer import (LeetCodeTokenizer, normalize_variables, 
                          BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def load_leetcode_problems(use_hf=True):
    """
    Load LeetCode problems. Tries HuggingFace dataset first,
    falls back to synthetic problems from leetcode_data.py.
    """
    if use_hf:
        try:
            from datasets import load_dataset
            print("[data] Loading HuggingFace LeetCodeDataset...")
            ds = load_dataset('newfacade/LeetCodeDataset', split='train')
            problems = []
            for ex in ds:
                # Some entries have 'completion', others have 'solution' or 'code'
                code = ex.get('completion') or ex.get('solution') or ex.get('code') or ''
                if not code or len(code) < 10:
                    continue
                name = ex.get('task_id') or ex.get('name') or ex.get('id') or f'prob_{len(problems)}'
                problems.append({
                    'name': str(name),
                    'solution': code,
                })
            print(f"[data] Loaded {len(problems)} problems from HuggingFace")
            if problems:
                return problems
        except Exception as e:
            print(f"[data] HF dataset failed ({e}), falling back to synthetic")
    
    # Fallback: synthetic problems
    from leetcode_data import PROBLEM_TEMPLATES
    print(f"[data] Using {len(PROBLEM_TEMPLATES)} synthetic problems")
    return PROBLEM_TEMPLATES


def prepare_training_data(problems, tokenizer, augment=5):
    """
    Normalize all solutions, tokenize, and optionally augment
    by shuffling variable name assignments.
    
    Args:
        augment: number of augmented variants per problem (VAR slots shuffled)
    Returns list of token sequences.
    """
    sequences = []
    all_vars = set()
    
    for prob in problems:
        code = prob['solution']
        # Normalize variable names once
        norm_code, vars_used = normalize_variables(code)
        all_vars.update(vars_used)
        seq = tokenizer.encode(norm_code)
        sequences.append(seq)
        
        # Augment: remap VAR slots to create varied training examples
        for _ in range(augment - 1):
            if len(vars_used) <= 1:
                break
            # Shuffle the VAR slot mapping
            slots = list(range(len(vars_used)))
            random.shuffle(slots)
            aug_code = norm_code
            for old_slot, new_slot in enumerate(slots):
                aug_code = aug_code.replace(f'VAR_{old_slot}', f'VAR_{new_slot}')
            aug_seq = tokenizer.encode(aug_code)
            sequences.append(aug_seq)
    
    print(f"[data] {len(sequences)} sequences ({len(problems)} orig × {augment}x augment)")
    print(f"[data] {len(all_vars)} unique variable names")
    print(f"[data] Total tokens: {sum(len(s) for s in sequences):,}")
    print(f"[data] Avg tokens/seq: {sum(len(s) for s in sequences)/len(sequences):.0f}")
    return sequences


def prepare_eval_problems(problems, tokenizer, held_out_names=None):
    """
    Prepare held-out problems for evaluation.
    Returns list of (name, signature_tokens, full_solution_tokens).
    """
    if held_out_names is None:
        # Default: hold out 5 random problems
        held_out_names = set(random.sample([p['name'] for p in problems], 
                                           min(5, len(problems))))
    
    eval_pairs = []
    for prob in problems:
        if prob['name'] not in held_out_names:
            continue
        code = prob['solution']
        norm_code, _ = normalize_variables(code)
        
        # Split into signature and body
        lines = norm_code.strip().split('\n')
        sig = lines[0]  # first line = function signature
        body = '\n'.join(lines[1:]) if len(lines) > 1 else ''
        
        sig_ids = tokenizer.encode(sig)
        full_ids = tokenizer.encode(norm_code)
        
        eval_pairs.append((prob['name'], sig_ids, full_ids))
    
    return eval_pairs


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def create_batch(sequences, batch_size, seq_len, pad_id):
    """Create a random batch from training sequences."""
    xs, ys = [], []
    for _ in range(batch_size):
        ids = random.choice(sequences)
        # Truncate or pad to seq_len+1
        if len(ids) > seq_len + 1:
            start = random.randint(0, len(ids) - seq_len - 1)
            ids = ids[start:start + seq_len + 1]
        else:
            ids = ids + [pad_id] * (seq_len + 1 - len(ids))
        
        xs.append(torch.tensor(ids[:seq_len], dtype=torch.long))
        ys.append(torch.tensor(ids[1:seq_len + 1], dtype=torch.long))
    
    return torch.stack(xs), torch.stack(ys)


@torch.no_grad()
def evaluate_model(model, tokenizer, eval_pairs, device, max_new=200, temp=0.3):
    """Evaluate model on held-out problems using keyword matching."""
    model.eval()
    correct = 0
    
    for name, sig_ids, full_ids in eval_pairs:
        prompt = torch.tensor([sig_ids], dtype=torch.long, device=device)
        gen_ids = model.generate(prompt, max_new=max_new, temp=temp, top_k=20, eos_id=EOS_ID)
        gen_text = tokenizer.decode(gen_ids[0].tolist())
        
        ok = score_by_keywords(name, gen_text)
        if ok:
            correct += 1
    
    model.train()
    return correct


def score_by_keywords(name, gen_text):
    """Simple keyword-based scoring."""
    checks = {
        'two_sum': ['seen', 'comp'],
        'contains_duplicate': ['seen', 'set'],
        'missing_number': ['//', 'sum'],
        'max_subarray': ['max_sum', 'cur_sum'],
        'merge_sorted': ['extend', 'append', 'while'],
        'single_number': ['^'],
        'fizzbuzz': ['Fizz', 'Buzz'],
        'reverse_string': ['[::-1]'],
        'is_palindrome': ['isalnum', 'alnum'],
        'plus_one': ['range', 'digits'],
        'move_zeroes': ['pos', 'nums'],
        'remove_duplicates': ['if not', 'range'],
    }
    keywords = checks.get(name, ['def', 'return'])
    return any(kw in gen_text.lower() for kw in keywords)


@torch.no_grad()
def evaluate_execution(model, tokenizer, problems, device, n_trials=10, max_new=200, temp=0.3):
    """
    Evaluate by actually executing generated code against test cases.
    Returns fraction of problems where generated code passes all tests.
    """
    model.eval()
    passed = 0
    total = 0
    
    # Only test problems that have test functions
    testable = [p for p in problems if 'test' in p and callable(p.get('test'))]
    if not testable:
        print("[exec_eval] No testable problems (need 'test' lambda in problem template)")
        model.train()
        return 0
    
    for prob in testable[:n_trials]:
        code = prob['solution']
        norm_code, _ = normalize_variables(code)
        sig = norm_code.strip().split('\n')[0]
        
        # Generate completion
        sig_ids = get_tokenizer().encode(sig)
        prompt = torch.tensor([sig_ids], dtype=torch.long, device=device)
        gen_ids = model.generate(prompt, max_new=max_new, temp=temp, top_k=20, eos_id=EOS_ID)
        gen_text = get_tokenizer().decode(gen_ids[0].tolist())
        
        # Try to execute
        try:
            # Extract function body
            body = gen_text.split('\n', 1)[1] if '\n' in gen_text else gen_text
            # Build full code
            full_code = sig + '\n' + body
            
            # Execute in sandbox
            local_ns = {}
            exec(full_code, {'__builtins__': __builtins__}, local_ns)
            fn = local_ns.get(prob.get('fn_name', ''))
            
            if fn and callable(fn):
                test_input = prob['test']()
                result = fn(**test_input)
                # Check against expected (re-execute original solution)
                orig_ns = {}
                exec(prob['solution'], {'__builtins__': __builtins__}, orig_ns)
                orig_fn = orig_ns[prob['fn_name']]
                expected = orig_fn(**test_input)
                if result == expected:
                    passed += 1
        except Exception:
            pass
        
        total += 1
    
    model.train()
    return passed, total


def train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[train] Device: {device}")
    
    # Tokenizer
    tokenizer = LeetCodeTokenizer()
    print(f"[train] Vocab size: {VOCAB_SIZE}")
    
    # Model
    model, config = make_model(
        vocab_size=VOCAB_SIZE,
        n_positions=args.max_seq_len,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        n_inner=args.n_inner,
        use_checkpoint=args.checkpoint,
        device=device,
    )
    
    # Load pretrained checkpoint if specified
    if args.load:
        print(f"[train] Loading checkpoint from {args.load}...")
        ckpt = torch.load(args.load, map_location=device)
        if 'model_state_dict' in ckpt:
            # Full checkpoint from our training
            model.load_state_dict(ckpt['model_state_dict'])
        else:
            model.load_state_dict(ckpt)
        print("[train] Checkpoint loaded")
    
    # Data
    if args.data and os.path.exists(args.data):
        import pickle
        print(f"[train] Loading pre-tokenized data from {args.data}...")
        with open(args.data, 'rb') as f:
            train_seqs = pickle.load(f)
        print(f"[train] {len(train_seqs)} sequences, "
              f"{sum(len(s) for s in train_seqs):,} tokens total")
        # Use random 5% for eval
        random.shuffle(train_seqs)
        split = int(len(train_seqs) * 0.95)
        eval_seqs = train_seqs[split:]
        train_seqs = train_seqs[:split]
        print(f"[train] Train: {len(train_seqs)}, Eval holdout: {len(eval_seqs)} sequences")
    else:
        problems = load_leetcode_problems(use_hf=not args.no_hf)
        train_seqs = prepare_training_data(problems, tokenizer)
    
    # Hold out some problems for eval (keyword-based, only for synthetic data)
    if args.data:
        eval_pairs = []  # Use different eval for pre-tokenized data
    else:
        held_out = set(random.sample([p['name'] for p in problems], min(5, len(problems))))
        eval_pairs = prepare_eval_problems(problems, tokenizer, held_out)
        print(f"[train] Held-out eval problems: {[n for n, _, _ in eval_pairs]}")
    
    # Optimizer
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                            betas=(0.9, 0.95))
    
    # LR schedule: cosine with linear warmup
    def get_lr(step):
        if step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        progress = (step - args.warmup_steps) / max(1, args.n_steps - args.warmup_steps)
        return args.lr * (args.min_lr + (1 - args.min_lr) * 0.5 * (1 + math.cos(math.pi * progress)))
    
    # Training loop
    model.train()
    t0 = time.time()
    best_eval = float('-inf') if not eval_pairs else 0
    loss_history = []
    
    # Progress file for monitoring
    progress_path = os.path.join(args.out_dir, 'progress.txt')
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"  Starting training: {args.n_steps} steps, batch={args.batch_size}, seq={args.max_seq_len}")
    print(f"  LR: {args.lr:.2e}, warmup: {args.warmup_steps}, weight_decay: {args.weight_decay}")
    print(f"  Grad accum: {args.grad_accum}, effective batch: {args.batch_size * args.grad_accum}")
    print(f"{'='*60}\n")
    
    def _fmt_time(seconds):
        h, r = divmod(int(seconds), 3600)
        m, s = divmod(r, 60)
        if h: return f"{h}h {m}m {s}s"
        if m: return f"{m}m {s}s"
        return f"{s}s"
    
    # Gradient accumulation
    grad_accum = getattr(args, 'grad_accum', 1)
    micro_step = 0
    opt_step = 0
    opt.zero_grad()
    
    try:
        from tqdm import tqdm
        pbar = tqdm(total=args.n_steps, desc='Training', unit='step', ncols=80)
    except ImportError:
        pbar = None
    
    for step in range(args.n_steps):
        # LR
        lr = get_lr(step)
        for g in opt.param_groups:
            g['lr'] = lr
        
        # Batch
        x, y = create_batch(train_seqs, args.batch_size, args.max_seq_len, PAD_ID)
        x, y = x.to(device), y.to(device)
        
        # Forward + backward (with grad accum)
        logits, loss = model(x, targets=y)
        (loss / grad_accum).backward()
        micro_step += 1
        
        if micro_step >= grad_accum:
            # Gradient clipping
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            
            opt.step()
            opt.zero_grad()
            micro_step = 0
            opt_step += 1
            
            loss_history.append(loss.item())
            
            # Progress bar
            if pbar:
                elapsed = time.time() - t0
                tok_sec = step * args.batch_size * grad_accum * args.max_seq_len / max(elapsed, 1)
                pbar.set_postfix({
                    'loss': f'{loss.item():.3f}',
                    'tok/s': f'{tok_sec:.0f}',
                    'lr': f'{lr:.1e}',
                })
                pbar.update(1)
        
        # Logging (every log_every optimizer steps)
        if opt_step > 0 and opt_step % args.log_every == 0:
                avg_loss = sum(loss_history[-100:]) / min(len(loss_history), 100)
                elapsed = time.time() - t0
                tok_per_sec = (step + 1) * args.batch_size * grad_accum * args.max_seq_len / max(elapsed, 1)
                msg = (f"Step {step:5d}/{args.n_steps} | loss={loss.item():.4f} "
                       f"avg={avg_loss:.4f} | lr={lr:.2e} | {tok_per_sec:.0f} tok/s | {elapsed:.0f}s")
                print(f"\n  {msg}")
                
                # Write progress file
                with open(progress_path, 'w') as pf:
                    pf.write(f"{msg}\n")
                    pf.write(f"progress: {step/args.n_steps*100:.1f}%\n")
                    pf.write(f"elapsed: {elapsed:.0f}s ({_fmt_time(elapsed)})\n")
                    if (step + 1) < args.n_steps:
                        eta = elapsed / (step + 1) * (args.n_steps - step - 1)
                        pf.write(f"eta: {eta:.0f}s ({_fmt_time(eta)})\n")
        
        # Evaluation
        if step % args.eval_every == 0 and step > 0:
            if eval_pairs:
                score = evaluate_model(model, tokenizer, eval_pairs, device)
                print(f"  >>> Eval @ step {step}: {score}/{len(eval_pairs)} correct")
            else:
                # Compute eval loss on held-out sequences (use small batch to avoid OOM)
                model.eval()
                torch.cuda.empty_cache()
                eval_loss = 0
                eval_bs = min(args.batch_size, 32)  # small batch for eval
                n_eval = min(20, len(eval_seqs))
                for _ in range(n_eval):
                    x, y = create_batch(eval_seqs, eval_bs, args.max_seq_len, PAD_ID)
                    x, y = x.to(device), y.to(device)
                    _, l = model(x, targets=y)
                    eval_loss += l.item()
                eval_loss /= max(n_eval, 1)
                model.train()
                torch.cuda.empty_cache()
                print(f"  >>> Eval @ step {step}: eval_loss={eval_loss:.4f}")
                score = -eval_loss  # lower loss = better
            
            # Generate code samples for dashboard
            try:
                from leetcode_data import PROBLEM_TEMPLATES
                test_probs = [p for p in PROBLEM_TEMPLATES if p['name'] in 
                             ['two_sum','contains_duplicate','missing_number','max_subarray']][:2]
                samples = []
                for prob in test_probs:
                    code = prob['solution']
                    norm, _ = normalize_variables(code)
                    sig = norm.strip().split('\n')[0]
                    sig_ids = tokenizer.encode_ordinary(sig + '\n')
                    prompt = torch.tensor([[BOS_ID] + sig_ids], dtype=torch.long, device=device)
                    with torch.no_grad():
                        gen = model.generate(prompt, max_new=150, temp=0.6, top_k=30, eos_id=EOS_ID)
                        gen_text = tokenizer.decode(gen[0].tolist())
                        body = gen_text[len(tokenizer.decode([BOS_ID] + sig_ids)):]
                    samples.append({'problem': prob['name'], 'reward': 'sample',
                                   'body': body[:200].strip(), 'temp': '0.6'})
                with open(os.path.join(args.out_dir, 'samples.json'), 'w') as f:
                    json.dump(samples, f)
            except: pass
            
            if score > best_eval:
                best_eval = score
                save_path = os.path.join(args.out_dir, 'model_best.pt')
                os.makedirs(args.out_dir, exist_ok=True)
                torch.save({
                    'step': step,
                    'model_state_dict': model.state_dict(),
                    'config': {k: v for k, v in vars(config).items() if not k.startswith('_')},
                    'loss': loss.item(),
                    'eval_score': score,
                }, save_path)
                print(f"  >>> Saved best model (score={score}) to {save_path}")
    
    # Final save
    elapsed = time.time() - t0
    final_path = os.path.join(args.out_dir, 'model_final.pt')
    os.makedirs(args.out_dir, exist_ok=True)
    torch.save({
        'step': args.n_steps,
        'model_state_dict': model.state_dict(),
        'config': {k: v for k, v in vars(config).items() if not k.startswith('_')},
        'loss_history': loss_history,
        'best_eval': best_eval,
        'elapsed': elapsed,
    }, final_path)
    
    print(f"\n{'='*60}")
    print(f"  Training complete! {args.n_steps} steps in {elapsed:.0f}s")
    print(f"  Best eval score: {best_eval}/{len(eval_pairs)}")
    print(f"  Model saved to: {final_path}")
    print(f"{'='*60}")
    
    return model, best_eval


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Train LeetCode small LLM')
    
    # Model
    parser.add_argument('--n-embd', type=int, default=768)
    parser.add_argument('--n-layer', type=int, default=18)
    parser.add_argument('--n-head', type=int, default=12)
    parser.add_argument('--n-kv-head', type=int, default=4)
    parser.add_argument('--n-inner', type=int, default=6144)
    parser.add_argument('--max-seq-len', type=int, default=1024)
    
    # Training
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--n-steps', type=int, default=5000)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--min-lr', type=float, default=0.1)
    parser.add_argument('--warmup-steps', type=int, default=100)
    parser.add_argument('--weight-decay', type=float, default=0.1)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--no-hf', action='store_true', help='Skip HuggingFace, use synthetic data')
    parser.add_argument('--data', type=str, default=None,
                        help='Path to pre-tokenized .pkl file (skip download+tokenize)')
    parser.add_argument('--grad-accum', type=int, default=1,
                        help='Gradient accumulation steps')
    parser.add_argument('--load', type=str, default=None,
                        help='Path to model checkpoint for fine-tuning')
    parser.add_argument('--checkpoint', action='store_true',
                        help='Enable gradient checkpointing (reduces memory)')
    
    # Logging
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--eval-every', type=int, default=500)
    parser.add_argument('--out-dir', type=str, default='runs')
    
    args = parser.parse_args()
    
    # Make out_dir relative to script dir
    script_dir = os.path.dirname(os.path.abspath(__file__))
    args.out_dir = os.path.join(script_dir, args.out_dir)
    
    train(args)


if __name__ == '__main__':
    main()
