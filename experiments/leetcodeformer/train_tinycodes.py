"""train_tinycodes.py — Train on 1M-function TinyCodes dataset.

This is the last smart guy idea. With 433× more data than our 2310-example 
dataset, the model may be forced to learn patterns instead of memorize.
"""
import sys, math, time, random, os, re, json, torch
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id

from model import LeetCodeFormer, LCConfig

device = 'cuda'

# =====================================================================
# Model
# =====================================================================

cfg = LCConfig(
    vocab_size=8192, d_model=512, d_ff=1800,
    n_layers=6, n_heads=8, n_kv_heads=4,
    max_seq_len=2048, dropout=0.0,  # no dropout — pure memorization test
    ffn_type='swiglu', cp_rank=64,
    share_embeddings=True,
)

model = LeetCodeFormer(cfg).to(device)
total = sum(p.numel() for p in model.parameters())
print(f'TinyCodes Model: {total:,} ({total/1e6:.2f}M)')

# =====================================================================
# Data
# =====================================================================

print('Loading TinyCodes dataset...')
from datasets import load_dataset

# Try to load TinyCodes
# The dataset has ~1M Python functions from CodeSearchNet
try:
    ds = load_dataset('bigcode/tinycodes', split='train')
    print(f'TinyCodes loaded: {len(ds):,} examples')
    
    train_data = []
    # Take a subset — 100K functions is plenty
    max_examples = min(100000, len(ds))
    for i, ex in enumerate(ds):
        if i >= max_examples:
            break
        code = ex['content']
        # Simple filter: at least one function definition
        if 'def ' in code:
            # Compact format: single line
            lines = code.strip().split('\n')
            if len(lines) >= 2:
                sig = lines[0]
                body = '; '.join(l.strip() for l in lines[1:] if l.strip())
                compact = f"{sig} {body}" if body else sig
                if 15 < len(compact) < 450:  # reasonable length
                    train_data.append(compact)
        if (i + 1) % 25000 == 0:
            print(f'  Processed {i+1}/{max_examples}...')
    
    print(f'Total training examples: {len(train_data):,}')
    
except Exception as e:
    print(f'Could not load TinyCodes: {e}')
    print('Falling back to CodeParrot dataset...')
    # Fallback: use codeparrot (also large)
    ds = load_dataset('codeparrot/codeparrot-clean', split='train')
    train_data = []
    for i, ex in enumerate(ds):
        if i >= 50000:
            break
        code = ex['content']
        if 'def ' in code:
            lines = code.strip().split('\n')
            if len(lines) >= 2:
                sig = lines[0]
                body = '; '.join(l.strip() for l in lines[1:] if l.strip())
                compact = f"{sig} {body}" if body else sig
                if 15 < len(compact) < 450:
                    train_data.append(compact)
        if (i + 1) % 10000 == 0:
            print(f'  Processed {i+1}/50000...')
    print(f'Total training examples: {len(train_data):,}')

random.shuffle(train_data)

# =====================================================================
# Evaluation
# =====================================================================

EVAL = [
    ("two_sum", "def two_sum(nums, target):"),
    ("contains_duplicate", "def contains_duplicate(nums):"),
    ("missing_number", "def missing_number(nums):"),
    ("first_unique_char", "def first_unique_char(s):"),
    ("reverse_string", "def reverse_string(s):"),
    ("is_palindrome", "def is_palindrome(s):"),
    ("max_subarray", "def max_subarray(nums):"),
    ("merge_sorted", "def merge_sorted(a, b):"),
    ("fizzbuzz", "def fizzbuzz(n):"),
    ("is_power_of_three", "def is_power_of_three(n):"),
]

CHECK = {
    "two_sum": lambda s: 'seen' in s or 'complement' in s,
    "contains_duplicate": lambda s: 'seen' in s or 'set(' in s,
    "missing_number": lambda s: '//' in s and 'sum' in s,
    "first_unique_char": lambda s: 'get(' in s or 'cnt' in s,
    "reverse_string": lambda s: '[::-1]' in s,
    "is_palindrome": lambda s: 'isalnum' in s or 'alnum' in s or 'lower' in s,
    "max_subarray": lambda s: 'max_sum' in s or 'cur_sum' in s,
    "merge_sorted": lambda s: 'extend' in s or ('while' in s and 'append' in s),
    "fizzbuzz": lambda s: 'Fizz' in s and 'Buzz' in s,
    "is_power_of_three": lambda s: '%' in s and '//' in s,
}

@torch.no_grad()
def evaluate(best_of_n=1, temp=0.4):
    model.eval()
    correct = 0
    for name, sig in EVAL:
        best_sol = ""
        for _ in range(best_of_n):
            prompt = f"{sig}\n"
            inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
            out = model.generate(inp, max_new=120, temp=temp, top_k=30)
            gen = tok.decode(out[0].tolist())
            sol = gen[len(prompt):].strip()
            if len(sol) > len(best_sol):
                best_sol = sol
        rule = CHECK.get(name, lambda s: False)
        if rule(best_sol): correct += 1
    return correct

# =====================================================================
# Training
# =====================================================================

N_STEPS = 50000
SEQ_LEN = 256
BATCH_SIZE = 8
t0 = time.time()
best_score = 0

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)

print('\nTraining on TinyCodes...')
for step in range(N_STEPS):
    lr = 3e-4 * step / 200 if step < 200 else 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-200)/(N_STEPS-200)))/2)
    for g in opt.param_groups: g['lr'] = lr
    
    model.train()
    xs, ys = [], []
    for _ in range(BATCH_SIZE):
        ex = random.choice(train_data)
        i = tok.encode(ex, add_bos=True)
        if len(i) > SEQ_LEN + 1: i = i[:SEQ_LEN+1]
        elif len(i) < SEQ_LEN + 1: i = i + [pad] * (SEQ_LEN + 1 - len(i))
        xs.append(torch.tensor(i[:SEQ_LEN]))
        ys.append(torch.tensor(i[1:SEQ_LEN+1]))
    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    
    opt.zero_grad()
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)),
        y.view(-1),
        ignore_index=-1
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    
    if step % 5000 == 0:
        et = time.time() - t0
        score = evaluate(best_of_n=5, temp=0.4)
        best_score = max(best_score, score)
        print(f'step {step}: loss={loss.item():.4f}, score={score}/10, best={best_score}/10, time={et:.0f}s')

# Final eval
print(f'\n{"="*50}')
print(f'TinyCodes Training Complete | Best score: {best_score}/10')
for n in [1, 5, 10, 20]:
    s = evaluate(best_of_n=n, temp=0.4)
    print(f'  Best-of-{n}: {s}/10')
print(f'{"="*50}')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/tinycodes_model.pt')
print('Saved')
