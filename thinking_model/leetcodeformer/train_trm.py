"""
train_trm.py — Train TRM model on LeetCode data.
"""
import sys, math, time, random, json, os, torch
sys.path.insert(0, 'experiments/tinycoder')
sys.path.insert(0, 'experiments/leetcodeformer')

import importlib.util
spec_t = importlib.util.spec_from_file_location('tok', 'experiments/tinycoder/tokenizer.py')
tm = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tm)
tok = tm.TinyCoderTokenizer(); pad = tok.pad_id

from trm_model_v2 import TRMModel
from datasets import load_dataset
device = 'cuda'
print(f'Device: {device}')

# =====================================================================
# Data: LeetCode dataset + basic patterns in raw code format
# =====================================================================

print('Loading dataset...')
ds = load_dataset('newfacade/LeetCodeDataset', split='train')

# Extract functions from solutions
train_data = []
for ex in ds:
    code = ex['completion']
    # Find method body
    lines = code.split('\n')
    for i, line in enumerate(lines):
        if 'def ' in line and 'self' in line:
            sig = line.replace('(self, ', '(').replace('(self)', '()')
            import re
            sig = re.sub(r':\s*\w+\[?.*?\]?', '', sig)
            sig = re.sub(r'\s*->\s*\w+\[?.*?\]?', '', sig)
            body_lines = []
            indent = len(line) - len(line.lstrip())
            for l in lines[i+1:]:
                if not l.strip(): continue
                li = len(l) - len(l.lstrip())
                if li <= indent: break
                body_lines.append(l[indent+4:] if len(l) > indent+4 else '')
            if body_lines:
                compact = '; '.join(b for b in body_lines if b.strip())
                full = f"{sig} {compact}" if compact else sig
                if len(full) > 20:
                    train_data.append(full)
            break

# Add basic patterns
basics = [
    "def fibo(n): a,b=0,1; r=[]; for _ in range(n): r.append(a); a,b=b,a+b; return r",
    "def fact(n): return 1 if n<=1 else n*fact(n-1)",
    "def is_prime(n): if n<2: return False; for i in range(2,int(n**0.5)+1): if n%i==0: return False; return True",
    "def rev(s): return s[::-1]", "def avg(l): return sum(l)/len(l) if l else 0",
    "def pal(s): s=s.lower().replace(' ',''); return s==s[::-1]",
    "def circle_area(r): import math; return math.pi*r**2",
]
train_data.extend(basics)
random.shuffle(train_data)
print(f'Training examples: {len(train_data)}')

# =====================================================================
# Model
# =====================================================================

# We can increase capacity since TRM is only 7.5M — let's use more
model = TRMModel(vocab_size=8192, d_model=640, d_latent=512, 
                 n_recursion=12, d_ff=1280).to(device)
total = sum(p.numel() for p in model.parameters())
print(f'TRM model: {total:,} ({total/1e6:.2f}M)')
# Should still be under 20M

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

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
def evaluate(best_of_n=1):
    model.eval()
    correct = 0
    for name, sig in EVAL:
        best_sol = ""
        for _ in range(best_of_n):
            prompt = f"{sig}\n"
            inp = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
            out = model.generate(inp, max_new=120, temp=0.4, top_k=30)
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

N_STEPS = 20000
SEQ_LEN = 256
BATCH_SIZE = 8
t0 = time.time()
best_score = 0

for step in range(N_STEPS):
    lr = 3e-4 if step < 100 else 3e-4 * (0.1 + 0.9*(1+math.cos(math.pi*(step-100)/(N_STEPS-100)))/2)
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
    
    _, loss = model(x, targets=y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
    
    if step % 5000 == 0:
        et = time.time() - t0
        score = evaluate(best_of_n=5)
        best_score = max(best_score, score)
        print(f'step {step}: loss={loss.item():.4f}, score={score}/10, best={best_score}/10, time={et:.0f}s')

# Final eval with various best-of-N
print(f'\n{"="*50}')
print(f'TRM Training Complete')
print(f'Best score: {best_score}/10')
for n in [1, 5, 10, 20]:
    s = evaluate(best_of_n=n)
    print(f'  Best-of-{n}: {s}/10')
print(f'{"="*50}')

os.makedirs('experiments/leetcodeformer/runs', exist_ok=True)
torch.save(model.state_dict(), 'experiments/leetcodeformer/runs/trm_model.pt')
print('Saved')
